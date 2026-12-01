/* Standalone Phase 23 software reference. No board or MMIO access. */
#define _POSIX_C_SOURCE 200809L
#include "p21a_epilogue.h"
#include "p22_contract/p22_vc.h"
#include "qwen_group_dot.h"

#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum {
    LAYERS = 28, HIDDEN = 1536, INTER = 8960, HEADS = 12, DIM = 128,
    KV = 2 * DIM, RECORD = DIM + 4, STRIDE = 4 * RECORD, Q24 = 1 << 24
};

typedef struct {
    const uint8_t *packed, *scale, *bias;
    unsigned rows, cols, bits;
} mat;

typedef struct {
    const uint8_t *rms_in, *rms_ffn;
    mat q, k, v, o, gate, up, down;
} layer;

typedef struct {
    const uint8_t *image, *final_rms, *rope, *exp;
    size_t size, offset;
    unsigned position;
    mat tied;
    layer layers[LAYERS];
    uint8_t *cache;
    int32_t x[HIDDEN], norm[HIDDEN], q[HIDDEN], k[KV], v[KV], mix[HIDDEN], gate[INTER], up[INTER];
} model;

static uint32_t u32(const uint8_t *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 |
           (uint32_t)p[3] << 24;
}

static int32_t s32(const uint8_t *p)
{
    const uint32_t u = u32(p);
    return u <= INT32_MAX ? (int32_t)u : -1 - (int32_t)(UINT32_MAX - u);
}

static const uint8_t *take(model *m, size_t size)
{
    const size_t at = (m->offset + 63) & ~(size_t)63;
    if (at > m->size || size > m->size - at)
        return NULL;
    m->offset = at + size;
    return m->image + at;
}

static int matrix(model *m, mat *w, unsigned rows, unsigned cols, unsigned bits, int bias)
{
    const size_t elements = (size_t)rows * cols;
    const uint8_t *packed = take(m, elements * bits / 8);
    const uint8_t *scale = take(m, elements / P22_GROUP * 4);
    *w = (mat){packed, scale, NULL, rows, cols, bits};
    if (bias)
        w->bias = take(m, 4u * rows);
    return w->packed && w->scale && (!bias || w->bias);
}

static int parse(model *m)
{
    const unsigned words[] = {1,64,LAYERS,HIDDEN,INTER,HEADS,2,DIM,P22_VOCAB,P22_CONTEXT};
    if (m->size < 64 || memcmp(m->image, "YSQ15B\0", 8))
        return 0;
    for (unsigned i = 0; i < sizeof(words) / sizeof(*words); ++i)
        if (u32(m->image + 8 + 4 * i) != words[i])
            return 0;
    const unsigned head_bits = u32(m->image + 48);
    if ((head_bits != 4 && head_bits != 8) || u32(m->image + 52) != 24 ||
        u32(m->image + 56) != P22_LUT_WORDS || u32(m->image + 60) != 4295)
        return 0;
    m->offset = 64;
    if (!matrix(m, &m->tied, P22_VOCAB, HIDDEN, head_bits, 0))
        return 0;
    for (unsigned i = 0; i < LAYERS; ++i) {
        layer *b = &m->layers[i];
        b->rms_in = take(m, 4u * HIDDEN);
        b->rms_ffn = take(m, 4u * HIDDEN);
        if (!b->rms_in || !b->rms_ffn ||
            !matrix(m, &b->q, HIDDEN, HIDDEN, 4, 1) ||
            !matrix(m, &b->k, KV, HIDDEN, 4, 1) ||
            !matrix(m, &b->v, KV, HIDDEN, 4, 1) ||
            !matrix(m, &b->o, HIDDEN, HIDDEN, 4, 0) ||
            !matrix(m, &b->gate, INTER, HIDDEN, 4, 0) ||
            !matrix(m, &b->up, INTER, HIDDEN, 4, 0) ||
            !matrix(m, &b->down, HIDDEN, INTER, 4, 0))
            return 0;
    }
    m->final_rms = take(m, 4u * HIDDEN);
    m->rope = take(m, (size_t)P22_CONTEXT * DIM * 4);
    m->exp = take(m, 4u * P22_LUT_WORDS);
    return m->final_rms && m->rope && m->exp && u32(m->exp) == Q24 &&
           ((m->offset + 63) & ~(size_t)63) == m->size;
}

void q15_close(model *m)
{
    if (m) {
        munmap((void *)m->image, m->size);
        free(m->cache);
        free(m);
    }
}

model *q15_open(const char *path)
{
    const int fd = open(path, O_RDONLY);
    if (fd < 0)
        return NULL;
    struct stat st;
    if (fstat(fd, &st) || st.st_size < 64 || (uintmax_t)st.st_size > SIZE_MAX) {
        close(fd);
        return NULL;
    }
    const size_t size = (size_t)st.st_size;
    const uint8_t *image = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (image == MAP_FAILED)
        return NULL;
    model *m = calloc(1, sizeof(*m));
    if (!m) {
        munmap((void *)image, size);
        return NULL;
    }
    m->size = size;
    m->image = image;
    if (!parse(m) || !(m->cache = malloc((size_t)LAYERS * P22_CONTEXT * STRIDE))) {
        q15_close(m);
        return NULL;
    }
    return m;
}

void q15_reset(model *m)
{
    m->position = 0;
}

typedef struct {
    int8_t code[INTER];
    int sum[INTER / P22_GROUP];
    uint32_t scale[INTER / P22_GROUP];
} activation;

static void a8(activation *a, const int32_t *src, unsigned n)
{
    for (unsigned i = 0; i < n; i += P22_GROUP) {
        int8_t *codes = a->code + i;
        const unsigned g = i / P22_GROUP;
        a->scale[g] = (uint32_t)p22_quant(src + i, codes, P22_GROUP);
        int sum = 0;
        for (unsigned j = 0; j < P22_GROUP; ++j)
            sum += codes[j];
        a->sum[g] = sum;
    }
}

static int32_t full_q16(int64_t x)
{
    return x < INT32_MIN ? INT32_MIN : x > INT32_MAX ? INT32_MAX : (int32_t)x;
}

static void project(const mat *w, const activation *a, int32_t *out, int residual_delta)
{
    const unsigned stride = P22_GROUP * w->bits / 8;
    for (unsigned first = 0; first < w->rows; first += P22_MAX_TILE) {
        const unsigned left = w->rows - first;
        const unsigned count = left < P22_MAX_TILE ? left : P22_MAX_TILE;
        int64_t acc[P22_MAX_TILE] = {0};
        for (unsigned g = 0; g < w->cols / P22_GROUP; ++g) {
            const size_t at = (size_t)g * w->rows + first;
            const uint8_t *weights = w->packed + at * stride;
            const uint8_t *scales = w->scale + 4 * at;
            const int8_t *act = a->code + g * P22_GROUP;
            for (unsigned i = 0; i < count; ++i) {
                const int dot = qwen_group_dot(weights + i * stride, act, P22_GROUP, w->bits, a->sum[g]);
                acc[i] += p21a_group_term(dot, u32(scales + 4u * i), a->scale[g]);
            }
        }
        for (unsigned i = 0; i < count; ++i) {
            const unsigned row = first + i;
            const int64_t value = acc[i] + (w->bias ? s32(w->bias + 4u * row) : 0);
            out[row] = residual_delta ? full_q16(value) : p21a_clamp(value);
        }
    }
}

static void embed(const mat *w, unsigned token, int32_t *out)
{
    for (unsigned g = 0; g < HIDDEN / P22_GROUP; ++g) {
        const size_t at = (size_t)g * w->rows + token;
        const uint8_t *p = w->packed + at * (P22_GROUP * w->bits / 8);
        const uint32_t scale = u32(w->scale + 4 * at);
        for (unsigned j = 0; j < P22_GROUP; ++j) {
            const int code = w->bits == 4 ? qwen_signed_nibble(p[j / 2] >> (4 * (j & 1))) :
                             (int)(p[j] ^ 128u) - 128;
            const uint64_t mag = (p21a_magnitude(code) * scale + 128u) >> 8;
            out[g * P22_GROUP + j] = p21a_clamp(code < 0 ? -(int64_t)mag : (int64_t)mag);
        }
    }
}

static void residual(int32_t *x, const int32_t *y)
{
    for (unsigned j = 0; j < HIDDEN; ++j)
        x[j] = full_q16((int64_t)x[j] + y[j]);
}

int q15_step(model *m, unsigned token, int32_t *logits)
{
    if (!m || token >= P22_VOCAB || m->position >= P22_CONTEXT)
        return -1;
    const unsigned pos = m->position;
    const uint8_t *rope = m->rope + (size_t)pos * DIM * 4;
    activation a;
    embed(&m->tied, token, m->x);
    for (unsigned i = 0; i < LAYERS; ++i) {
        const layer *b = &m->layers[i];
        p22_rms_width(m->x, b->rms_in, HIDDEN, m->norm);
        a8(&a, m->norm, HIDDEN);
        project(&b->q, &a, m->q, 0);
        project(&b->k, &a, m->k, 0);
        project(&b->v, &a, m->v, 0);
        p22_rotate_width(m->q, HEADS, DIM, rope);
        p22_rotate_width(m->k, 2, DIM, rope);
        uint8_t *cache = m->cache + (size_t)i * P22_CONTEXT * STRIDE;
        uint8_t *dst = cache + (size_t)pos * STRIDE;
        for (unsigned h = 0; h < 2; ++h) {
            p22_pack_kv8_width(m->k + h * DIM, DIM, dst + h * RECORD);
            p22_pack_kv8_width(m->v + h * DIM, DIM, dst + (2 + h) * RECORD);
        }
        if (p22_gqa_width(m->q, cache, pos + 1, HEADS, DIM, m->exp, m->mix))
            return -1;
        a8(&a, m->mix, HIDDEN);
        project(&b->o, &a, m->norm, 1);
        residual(m->x, m->norm);
        p22_rms_width(m->x, b->rms_ffn, HIDDEN, m->norm);
        a8(&a, m->norm, HIDDEN);
        project(&b->gate, &a, m->gate, 0);
        project(&b->up, &a, m->up, 0);
        p22_swiglu(m->gate, m->up, INTER / 2, m->exp);
        p22_swiglu(m->gate + INTER / 2, m->up + INTER / 2, INTER / 2, m->exp);
        a8(&a, m->gate, INTER);
        project(&b->down, &a, m->norm, 1);
        residual(m->x, m->norm);
    }
    if (logits) {
        p22_rms_width(m->x, m->final_rms, HIDDEN, m->norm);
        a8(&a, m->norm, HIDDEN);
        project(&m->tied, &a, logits, 0);
    }
    ++m->position;
    return 0;
}
