#define P21A_VECTOR_TRACE
#include "../c11_qwen_ref.c"
#include <errno.h>
#include <stdio.h>

static const char *directory;

static void emit_word(FILE *f, uint32_t word)
{
    const uint8_t data[] = {word, word >> 8, word >> 16, word >> 24};
    if (fwrite(data, 1, sizeof(data), f) != sizeof(data)) {
        perror("fixture write");
        exit(1);
    }
}

static FILE *fixture(const char *name, const char *suffix, unsigned layer,
                     unsigned pos, unsigned first)
{
    char path[4096];
    const int n = snprintf(path, sizeof(path), "%s/l%02u-t%u-%s-%06u.%s",
                           directory, layer, pos, name, first, suffix);
    if (n < 0 || (size_t)n >= sizeof(path))
        exit(1);
    FILE *f = fopen(path, "wb");
    if (!f) {
        perror(path);
        exit(1);
    }
    return f;
}

static void emit(const qwen_reference *m, const matrix *mat, const activation *input,
                 unsigned layer, unsigned first, const char *name, const int32_t *gold)
{
    const unsigned groups = mat->inputs / P21A_GROUP;
    const unsigned left = mat->outputs - first, width = left < P21A_TILE ? left : P21A_TILE;
    const unsigned passes = mat->fine ? 2u : 1u, stride = P21A_GROUP * mat->bits / 8u;
    const int block16 = mat->permutation != NULL;
    const unsigned header[] = {(unsigned)block16, width, groups, passes, mat->bits, first, mat->outputs, 0};
    FILE *job = fixture(name, "job", layer, m->position, first);
    FILE *reference = fixture(name, "gold", layer, m->position, first);
    if (fwrite("P21AVEC1", 1, 8, job) != 8)
        exit(1);
    for (unsigned i = 0; i < sizeof(header) / sizeof(*header); ++i)
        emit_word(job, header[i]);
    for (unsigned pass = 0; pass < passes; ++pass)
        for (unsigned g = 0; g < groups; ++g) {
            const int8_t *a = input->a8 + g * P21A_GROUP;
            int sum = 0;
            for (unsigned i = 0; i < P21A_GROUP; ++i)
                sum += a[i];
            for (unsigned i = 0; i < width; ++i) {
                const unsigned c = first + i;
                const size_t at = block16 ? ((size_t)(c / 16u) * groups + g) * 16u + c % 16u :
                                             (size_t)g * mat->outputs + c;
                const uint8_t *w = (pass ? mat->fine : mat->packed) + at * stride;
                emit_word(job, (uint32_t)group_dot(w, a, P21A_GROUP, mat->bits, sum));
            }
        }
    for (unsigned g = 0; g < groups; ++g)
        emit_word(job, (uint32_t)input->groups[g]);
    for (unsigned g = 0; g < groups; ++g) {
        const unsigned step = block16 ? 16 : 1;
        for (unsigned c = first; c < first + width; c += step)
            emit_word(job, u32(mat->scale + ((size_t)g * (mat->outputs / step) + c / step) * 4u));
    }
    for (unsigned i = 0; i < width; ++i) {
        const unsigned c = first + i;
        const uint32_t word = block16 ? u32(mat->equalizer + c * 4u) :
                                        mat->bias ? u32(mat->bias + c * 4u) : 0;
        emit_word(job, word);
    }
    for (unsigned i = 0; i < width; ++i) {
        const unsigned c = first + i;
        const unsigned logical = block16 ? u32(mat->permutation + c * 4u) : c;
        if (block16)
            emit_word(job, logical);
        emit_word(reference, (uint32_t)gold[logical]);
    }
    if (fclose(job) || fclose(reference))
        exit(1);
}

static void p21a_trace_projection(const qwen_reference *m, const matrix *mat,
                                  const activation *input, unsigned layer)
{
    const char *name = "head";
    if (layer < QWEN_LAYERS) {
        const block *b = &m->layer[layer];
        const matrix *const parts[] = {&b->q, &b->k, &b->v, &b->o, &b->gate, &b->up, &b->down};
        const char *const names[] = {"q", "k", "v", "o", "gate", "up", "down"};
        unsigned i = 0;
        while (i < sizeof(parts) / sizeof(*parts) && parts[i] != mat)
            ++i;
        if (i == sizeof(parts) / sizeof(*parts))
            exit(1);
        name = names[i];
        if (m->position && i != 4 && i != 5)
            return;
    }
    if (!m->position)
        fprintf(stderr, "P21A_SHAPE %u,%s,%u,%u,%u,%u,%u\n", layer, name,
                mat->inputs, mat->outputs, mat->bits, mat->permutation != NULL, mat->fine ? 2u : 1u);
    if (layer != 0 && layer != 12 && layer != 23 && layer != QWEN_LAYERS)
        return;
    int32_t *gold = malloc((size_t)mat->outputs * sizeof(*gold));
    if (!gold)
        exit(1);
    if (mat->permutation) {
        if (linear_block16(mat, input, gold, NULL))
            exit(1);
    } else {
        linear(mat, input, gold);
    }
    emit(m, mat, input, layer, 0, name, gold);
    if (mat->outputs > P21A_TILE)
        emit(m, mat, input, layer, (mat->outputs - 1) / P21A_TILE * P21A_TILE, name, gold);
    if (layer == QWEN_LAYERS)
        emit(m, mat, input, layer, 75904, name, gold);
    free(gold);
}

int main(int argc, char **argv)
{
    if (argc < 4) {
        fputs("Usage: p21a_vectors_emit H2.bin OUTPUT_DIRECTORY TOKEN_ID [TOKEN_ID ...]\n", stderr);
        return 2;
    }
    directory = argv[2];
    qwen_reference *model = qwen_reference_open(argv[1]);
    if (c21_qwen_enable(model, 1)) {
        qwen_reference_close(model);
        return 1;
    }
    int status = 0;
    for (int i = 3; i < argc; ++i) {
        errno = 0;
        char *end;
        const unsigned long token = strtoul(argv[i], &end, 10);
        if (errno || end == argv[i] || *end || token >= QWEN_VOCAB ||
            !qwen_reference_step(model, (unsigned)token)) {
            status = 1;
            break;
        }
    }
    qwen_reference_close(model);
    return status;
}
