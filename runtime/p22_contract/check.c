/* Standalone C99 checker for the published P22V binary fixtures. */
#include "p22_vc.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { HEADER = 16, TOP = 1, RMS, SWI, ROPE, KV, GQA, BOUND = 1 << 26 };

typedef struct {
    uint8_t *data;
    size_t bytes;
} file_data;

static file_data load(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        exit(1);
    }
    if (fseek(f, 0, SEEK_END))
        exit(1);
    const long length = ftell(f);
    if (length < 0 || length > (2L << 20) || fseek(f, 0, SEEK_SET))
        exit(1);
    const size_t n = (size_t)length;
    uint8_t *buffer = malloc(n ? n : 1);
    if (!buffer)
        exit(1);
    const int valid = fread(buffer, 1, n, f) == n;
    if (fclose(f) || !valid)
        exit(1);
    return (file_data){buffer, n};
}

static uint32_t u32(const uint8_t *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 |
           (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static int32_t s32(const uint8_t *p)
{
    const uint32_t u = u32(p);
    return u > INT32_MAX ? -1 - (int32_t)(UINT32_MAX - u) : (int32_t)u;
}

static void put32(uint8_t *dst, uint32_t x)
{
    for (unsigned i = 0; i < 4; ++i)
        dst[i] = (uint8_t)(x >> (i * 8));
}

static int decode(int32_t *x, const uint8_t *in, unsigned width, int32_t bound)
{
    for (unsigned i = 0; i < width; ++i) {
        x[i] = s32(in + 4 * i);
        if (x[i] < -bound || x[i] > bound)
            return -1;
    }
    return 0;
}

static unsigned output_tensor(uint8_t *out, const int32_t *x, unsigned n)
{
    for (unsigned i = 0; i < n; ++i)
        put32(out + 4 * i, (uint32_t)x[i]);
    for (unsigned i = 0; i < n; i += 64) {
        int8_t a[64];
        const int32_t scale = p22_quant(x + i, a, 64);
        for (unsigned j = 0; j < 64; ++j)
            out[4 * n + i + j] = (uint8_t)a[j];
        put32(out + 5 * n + i / 16, (uint32_t)scale);
    }
    return 5 * n + n / 16;
}

static int verify_records(const uint8_t *cache, unsigned n)
{
    for (unsigned i = 0; i < n * 4; ++i, cache += P22_CACHE_HEAD) {
        const uint32_t scale = u32(cache + 64);
        if (!scale || scale > (BOUND + 63) / 127 || memchr(cache, 128, 64))
            return -1;
    }
    return 0;
}

static int eval(const file_data *f, const uint8_t *exp, uint8_t *out)
{
    if (f->bytes < HEADER || memcmp(f->data, "P22V", 4))
        return -1;
    const uint32_t op = u32(f->data + 4), n = u32(f->data + 8), arg = u32(f->data + 12);
    const uint8_t *in = f->data + HEADER;
    const size_t length = f->bytes - HEADER;
    int32_t x[P22_INTER], aux[P22_INTER];
    if (op == TOP && n == P22_VOCAB && arg <= 1 && length == n * 4u) {
        p22_top head;
        uint32_t id;
        p22_top_init(&head);
        for (unsigned i = 0; i < n; i += P22_MAX_TILE) {
            const unsigned width = n - i < P22_MAX_TILE ? n - i : P22_MAX_TILE;
            for (unsigned j = 0; j < width; ++j)
                x[j] = s32(in + (i + j) * 4u);
            if (p22_top_push(&head, i, x, width))
                return -1;
        }
        if (p22_top_finish(&head, arg, &id, out + 4))
            return -1;
        put32(out, id);
        return 20;
    }
    if (arg)
        return -1;
    if (op == RMS && n == P22_HIDDEN && length == n * 8u) {
        if (decode(x, in, n, BOUND))
            return -1;
        p22_rms(x, in + 4 * n, aux);
        return (int)output_tensor(out, aux, n);
    }
    if (op == SWI && n && n <= P22_INTER && n % 64 == 0 && length == n * 8u) {
        if (decode(x, in, n, BOUND) || decode(aux, in + 4 * n, n, BOUND))
            return -1;
        p22_swiglu(x, aux, n, exp);
        return (int)output_tensor(out, x, n);
    }
    if (op == ROPE && n && n <= 16 && length == (n + 1) * 256u) {
        if (decode(aux, in, 64, 65536) || decode(x, in + 256, n * 64, BOUND))
            return -1;
        p22_rotate(x, n, in);
        for (unsigned i = 0; i < n * 64; ++i)
            put32(out + 4 * i, (uint32_t)x[i]);
        return (int)(n * 256);
    }
    if (op == KV && n == 4 && length == n * 256u) {
        if (decode(x, in, n * 64, BOUND))
            return -1;
        for (unsigned i = 0; i < n; ++i)
            p22_pack_kv8(x + i * 64, out + i * 68);
        return (int)(n * 68);
    }
    if (op == GQA && n && n <= P22_CONTEXT && length == P22_HIDDEN * 4u + n * P22_CACHE_TOKEN) {
        const uint8_t *cache = in + P22_HIDDEN * 4;
        if (decode(x, in, P22_HIDDEN, BOUND) || verify_records(cache, n) ||
            p22_gqa(x, cache, n, exp, aux))
            return -1;
        return (int)output_tensor(out, aux, P22_HIDDEN);
    }
    return -1;
}

static int check_case(const char *input, const char *golden, const uint8_t *exp)
{
    const file_data in = load(input), expected = load(golden);
    uint8_t got[5 * P22_INTER + P22_INTER / 16];
    const int n = eval(&in, exp, got);
    const int pass = n >= 0 && (size_t)n == expected.bytes && !memcmp(expected.data, got, expected.bytes);
    if (pass)
        printf("PASS %s (%d bytes)\n", input, n);
    else
        fprintf(stderr, "FAIL %s (actual length %d, expected %zu)\n", input, n, expected.bytes);
    free(in.data);
    free(expected.data);
    return !pass;
}

int main(int argc, char **argv)
{
    if (argc < 4 || argc % 2)
        return 2;
    file_data exp = load(argv[1]);
    int invalid = exp.bytes != 4u * P22_LUT_WORDS || u32(exp.data) != 1u << 24;
    for (unsigned i = 1; !invalid && i < P22_LUT_WORDS; ++i)
        invalid = u32(exp.data + 4 * i) > u32(exp.data + 4 * (i - 1));
    if (invalid) {
        fputs("invalid EXP ROM\n", stderr);
        free(exp.data);
        return 1;
    }
    int fail = 0;
    for (int i = 2; i < argc; i += 2)
        fail |= check_case(argv[i], argv[i + 1], exp.data);
    free(exp.data);
    return fail;
}
