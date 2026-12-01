/* Strict C99 replay of Python-generated little-endian contract vectors. */
#include "p22_vc.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { H = 1536, SW = 8960, D = 128, KV = 528 };

static uint8_t *read_bytes(const char *dir, const char *name, size_t bytes)
{
    char path[4096];
    if (snprintf(path, sizeof(path), "%s/%s", dir, name) >= (int)sizeof(path))
        exit(2);
    FILE *f = fopen(path, "rb");
    uint8_t *p = malloc(bytes);
    if (!f || !p || fread(p, 1, bytes, f) != bytes || fgetc(f) != EOF || fclose(f)) {
        fprintf(stderr, "cannot read %s (%zu bytes)\n", path, bytes);
        exit(2);
    }
    return p;
}

static void compare(const char *dir, const char *name, const void *data, size_t bytes)
{
    uint8_t *expected = read_bytes(dir, name, bytes);
    if (memcmp(data, expected, bytes)) {
        fprintf(stderr, "%s does not match\n", name);
        exit(1);
    }
    free(expected);
    printf("%s %zu B PASS\n", name, bytes);
}

static void groups(const int32_t *x, int8_t *a, int32_t *scale, unsigned width)
{
    for (unsigned i = 0; i < width; i += P22_GROUP)
        scale[i / P22_GROUP] = p22_quant(x + i, a + i, P22_GROUP);
}

int main(int argc, char **argv)
{
    const uint16_t le = 1;
    if (argc != 2 || *(const uint8_t *)&le != 1 || sizeof(int32_t) != 4)
        return 2;
    const char *dir = argv[1];
    uint8_t *lut = read_bytes(dir, "exp.u32", 4u * P22_LUT_WORDS);
    const unsigned widths[] = {896, 1536, 2048};
    char file[64];
    for (unsigned i = 0; i < sizeof(widths) / sizeof(*widths); ++i) {
        const unsigned n = widths[i];
        snprintf(file, sizeof(file), "rms-%u.x", n);
        int32_t *x = (int32_t *)read_bytes(dir, file, 4u * n);
        snprintf(file, sizeof(file), "rms-%u.gamma", n);
        uint8_t *gamma = read_bytes(dir, file, 4u * n);
        int32_t o[2048], s[32];
        int8_t a[2048];
        p22_rms_width(x, gamma, n, o);
        groups(o, a, s, n);
        snprintf(file, sizeof(file), "rms-%u.q16", n);
        compare(dir, file, o, 4u * n);
        snprintf(file, sizeof(file), "rms-%u.a8", n);
        compare(dir, file, a, n);
        snprintf(file, sizeof(file), "rms-%u.scale", n);
        compare(dir, file, s, 4u * (n / P22_GROUP));
        free(x);
        free(gamma);
    }
    int32_t *gate = (int32_t *)read_bytes(dir, "swiglu.gate", 4 * SW);
    int32_t *up = (int32_t *)read_bytes(dir, "swiglu.up", 4 * SW);
    p22_swiglu(gate, up, SW / 2, lut);
    p22_swiglu(gate + SW / 2, up + SW / 2, SW / 2, lut);
    compare(dir, "swiglu.q16", gate, 4 * SW);
    int32_t sw_s[SW / P22_GROUP];
    int8_t sw_a[SW];
    groups(gate, sw_a, sw_s, SW);
    compare(dir, "swiglu.a8", sw_a, SW);
    compare(dir, "swiglu.scale", sw_s, sizeof(sw_s));
    free(gate);
    free(up);

    int32_t *q = (int32_t *)read_bytes(dir, "rope.q", 4 * H);
    int32_t *k = (int32_t *)read_bytes(dir, "rope.k", 8 * D);
    int32_t *v = (int32_t *)read_bytes(dir, "kv.v", 8 * D);
    uint8_t *angles = read_bytes(dir, "rope.trig", 4 * D);
    uint8_t packed[KV];
    p22_rotate_width(q, 12, D, angles);
    p22_rotate_width(k, 2, D, angles);
    compare(dir, "rope.q16.q", q, 4 * H);
    compare(dir, "rope.q16.k", k, 8 * D);
    for (unsigned h = 0; h < 2; ++h) {
        p22_pack_kv8_width(k + h * D, D, packed + h * (D + 4));
        p22_pack_kv8_width(v + h * D, D, packed + (2 + h) * (D + 4));
    }
    compare(dir, "kv.token", packed, KV);
    free(k);
    free(v);
    free(angles);

    uint8_t *cache = read_bytes(dir, "kv.pool", P22_CONTEXT * KV);
    const unsigned valid[] = {32, 480, 481, 2048};
    int32_t context[H];
    for (unsigned i = 0; i < sizeof(valid) / sizeof(*valid); ++i) {
        if (p22_gqa_width(q, cache, valid[i], 12, D, lut, context))
            return 1;
        snprintf(file, sizeof(file), "gqa-%u.q16", valid[i]);
        compare(dir, file, context, sizeof(context));
    }
    free(cache);
    free(q);
    q = (int32_t *)read_bytes(dir, "gqa-wide.q", 4 * H);
    cache = read_bytes(dir, "gqa-wide.kv", 3 * KV);
    if (p22_gqa_width(q, cache, 3, 12, D, lut, context))
        return 1;
    compare(dir, "gqa-wide.q16", context, sizeof(context));
    free(cache);
    free(q);
    free(lut);
    return 0;
}
