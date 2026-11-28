#include "../c11_qwen_ref.c"

#include <assert.h>
#include <stdio.h>

static uint32_t prng = 51877;
static uint32_t next(void)
{
    prng = prng * UINT32_C(1664525) + UINT32_C(1013904223);
    return prng;
}

static void put32(uint8_t *out, uint32_t v)
{
    for (unsigned i = 0; i < 4; ++i)
        out[i] = (uint8_t)(v >> (i * 8));
}

int main(void)
{
    for (unsigned shift = 0; shift <= 52; ++shift) {
        const uint64_t divisor = UINT64_C(1) << shift;
        for (int offset = -2; offset <= 2; ++offset) {
            const int64_t value = (int64_t)(divisor * 3 + divisor / 2) + offset;
            assert(round_even_shift(value, shift) == round_even(value, divisor));
            assert(round_even_shift(-value, shift) == round_even(-value, divisor));
        }
    }
    for (unsigned repeat = 0; repeat < 4096; ++repeat) {
        int32_t dots[19], output[16] = {0};
        int64_t sums[19] = {0};
        uint8_t weight[19 * 4 + 1];
        const unsigned gain = repeat % 257u;
        const int32_t scale = (int32_t)(next() % 10000000);
        for (unsigned i = 0; i < 19; ++i) {
            dots[i] = (int32_t)(next() % 260097) - 130048;
            put32(weight + 1 + i * 4, next());
        }
        accumulate_block16(output, dots, gain);
        for (unsigned i = 0; i < 16; ++i)
            assert(output[i] == round_even((int64_t)dots[i] * gain, 256));
        for (unsigned i = 0; i < 19; ++i)
            dots[i] = (int32_t)(next() % 4161537u) - 2080768;
        sum_partial_row(sums, dots, weight + 1, 19, 1, scale);
        for (unsigned i = 0; i < 19; ++i) {
            const int64_t prod = (int64_t)dots[i] * u32(weight + 1 + 4 * i);
            const int64_t reference = (prod / Q24) * scale + rounded((prod % Q24) * scale, Q24);
            assert(sums[i] == reference);
        }
    }
    puts("C18C signed ties, block16 and raw Q24 projection extremes PASS");
    return 0;
}
