#include <stdio.h>
#include <string.h>

#include "p21a_epilogue.h"

static int failed;

static uint32_t word(FILE *file)
{
    uint8_t data[4];
    if (failed || fread(data, 1, sizeof(data), file) != sizeof(data)) {
        failed = 1;
        return 0;
    }
    return (uint32_t)data[0] | (uint32_t)data[1] << 8 |
           (uint32_t)data[2] << 16 | (uint32_t)data[3] << 24;
}

static int32_t signed_word(FILE *file)
{
    const uint32_t value = word(file);
    return value <= INT32_MAX ? (int32_t)value : -(int32_t)(UINT32_MAX - value) - 1;
}

static int check(FILE *job, FILE *gold)
{
    uint8_t magic[8];
    if (fread(magic, 1, sizeof(magic), job) != sizeof(magic) || memcmp(magic, "P21AVEC1", 8))
        return 1;
    const unsigned mode = word(job), width = word(job), groups = word(job);
    const unsigned planes = word(job), bits = word(job), first = word(job), channels = word(job);
    if (word(job) || !width || width > P21A_TILE || channels > 151936 || first > channels ||
        width > channels - first)
        return 1;

    if (mode == 2) {
        if (groups || planes || bits)
            return 1;
        p21a_top1 top = {{0, 0}, {UINT32_MAX, UINT32_MAX}};
        for (unsigned c = 0; c < width; ++c) {
            const int32_t value = signed_word(job);
            if (value != p21a_clamp(value))
                return 1;
            p21a_top1_add(&top, value, first + c);
        }
        for (unsigned i = 0; i < 2; ++i)
            if (word(gold) != top.id[i] || signed_word(gold) != top.value[i])
                return 1;
        for (unsigned i = 0; i < 4; ++i)
            if (word(gold))
                return 1;
    } else {
        if (!groups || groups > P21A_MAX_GROUPS || (bits != 4 && bits != 8) ||
            (mode == 0 ? planes != 1 : mode != 1 || bits != 4 || !planes || planes > 2 ||
             groups > 14 || (first | width) % 16))
            return 1;
        const unsigned columns = mode ? width / 16 : width;
        const uint32_t limit = 64u * 127u * (1u << (bits - 1));
        int32_t dots[2 * P21A_MAX_GROUPS * P21A_TILE], bias[P21A_TILE];
        uint32_t a[P21A_MAX_GROUPS], w[P21A_MAX_GROUPS * P21A_TILE];
        uint32_t eq[P21A_TILE];
        uint8_t used[151936] = {0};
        for (unsigned i = 0; i < planes * groups * width; ++i) {
            dots[i] = signed_word(job);
            if (p21a_magnitude(dots[i]) > limit)
                return 1;
        }
        for (unsigned i = 0; i < groups; ++i) {
            a[i] = word(job);
            if (!a[i] || a[i] > P21A_MAX_A)
                return 1;
        }
        for (unsigned i = 0; i < groups * columns; ++i) {
            w[i] = word(job);
            if (mode && (!w[i] || w[i] > P21A_BOUND))
                return 1;
        }
        for (unsigned c = 0; c < width; ++c) {
            if (mode) {
                eq[c] = word(job);
                if (!eq[c] || eq[c] > (1u << 20))
                    return 1;
            } else {
                bias[c] = signed_word(job);
            }
        }
        if (mode)
            for (unsigned c = 0; c < width; ++c) {
                const unsigned index = word(job);
                if (index >= channels || used[index]++)
                    return 1;
            }
        for (unsigned c = 0; c < width; ++c) {
            int32_t result;
            if (mode) {
                uint64_t maximum = 1, gain[P21A_MAX_GROUPS];
                for (unsigned g = 0; g < groups; ++g) {
                    gain[g] = (uint64_t)w[g * columns + c / 16] * a[g];
                    if (gain[g] > maximum)
                        maximum = gain[g];
                }
                const unsigned e = p21a_exponent(maximum);
                int32_t sum = 0;
                for (unsigned g = 0; g < groups; ++g)
                    for (unsigned p = 0; p < planes; ++p)
                        sum += p21a_block16_term(dots[(p * groups + g) * width + c],
                                                  p21a_coefficient(gain[g], e, p));
                result = p21a_block16_q16(sum, eq[c], e);
            } else {
                int64_t sum = bias[c];
                for (unsigned g = 0; g < groups; ++g)
                    sum += p21a_group_term(dots[g * width + c], w[g * columns + c], a[g]);
                result = p21a_clamp(sum);
            }
            if (result != signed_word(gold))
                return 1;
        }
    }
    return failed || fgetc(job) != EOF || fgetc(gold) != EOF || ferror(job) || ferror(gold);
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fputs("Usage: check_vector INPUT.job EXPECTED.gold\n", stderr);
        return 2;
    }
    FILE *job = fopen(argv[1], "rb"), *gold = fopen(argv[2], "rb");
    const int rc = !job || !gold || check(job, gold);
    if (job)
        fclose(job);
    if (gold)
        fclose(gold);
    if (rc)
        fprintf(stderr, "P21AVEC1 check failed: %s\n", argv[1]);
    return rc;
}
