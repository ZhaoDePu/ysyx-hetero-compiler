#include "../hal_reference_c6.c"
#include "c11b_rope_words.h"

#include <assert.h>

static void run(uint8_t *scratch, const uint32_t *code, const uint32_t entries[4])
{
    for (unsigned warp = 0; warp < 4; ++warp)
        for (unsigned lane = 0; lane < 16; ++lane)
            assert(!gpu_lane(code, scratch, 256 * 1024, entries[warp], lane));
}

static uint32_t load_word(const uint8_t *at)
{
    uint32_t value;
    memcpy(&value, at, sizeof(value));
    return value;
}

static void store_word(uint8_t *at, uint32_t value)
{
    memcpy(at, &value, sizeof(value));
}

static int32_t unpack(uint32_t word)
{
    return (int32_t)((word & 0x1fffffu) ^ 0x100000u) - 0x100000;
}

static void pack_boundary(uint8_t *scratch)
{
    static const int32_t dots[] = {-1048576, -1048575, -32769, -32768, -129, -1,
                                    0, 1, 128, 32767, 32768, 1048575};
    const unsigned count = sizeof(dots) / sizeof(*dots) / 3;
    for (unsigned i = 0; i < count * 3; ++i)
        store_word(scratch + i * 4, (uint32_t)dots[i]);
    store_word(scratch + 0x20000, count);
    run(scratch, c18b_pack21_words, c18b_pack21_pc);
    for (unsigned i = 0; i < count; ++i) {
        const uint32_t low = load_word(scratch + 0x10000 + i * 8);
        const uint32_t hi = load_word(scratch + 0x10004 + i * 8);
        assert(unpack(low) == dots[i * 3]);
        assert(unpack(low >> 21 | hi << 11) == dots[i * 3 + 1]);
        assert(unpack(hi >> 10) == dots[i * 3 + 2]);
    }
}

static void reduce_ties(uint8_t *scratch)
{
    enum { WIDTH = 80, GROUPS = 28 };
    int32_t expected[WIDTH] = {0};
    uint8_t *meta = scratch + 0x10000;
    store_word(meta, WIDTH);
    store_word(meta + 4, GROUPS);
    for (unsigned g = 0; g < GROUPS; ++g)
        for (unsigned p = 0; p < WIDTH / 16; ++p) {
            unsigned coeff = (g + p) % 7 == 0 ? 256 : 1 + (g * 97 + p * 17) % 255;
            if (g == 0)
                coeff = 128;
            store_word(meta + 32 + (g * (WIDTH / 16) + p) * 4, coeff);
            for (unsigned lane = 0; lane < 16; ++lane) {
                const unsigned channel = p * 16 + lane;
                const int32_t dot = g == 0 ? (int32_t)channel * 2 - 71 :
                    (int32_t)((g * 2111u + channel * 197u) % 65025u) - 40000;
                store_word(scratch + (g * WIDTH + channel) * 4, (uint32_t)dot);
                const int64_t value = (int64_t)dot * coeff;
                const int64_t abs_value = value < 0 ? -value : value;
                const int64_t q = abs_value / 256, r = abs_value % 256;
                const int32_t rounded = (int32_t)(q + (r > 128 || (r == 128 && (q & 1))));
                expected[channel] += value < 0 ? -rounded : rounded;
            }
        }
    run(scratch, c18b_reduce_words, c18b_reduce_pc);
    assert(!memcmp(expected, scratch, sizeof(expected)));
}

int main(void)
{
    uint8_t *scratch = calloc(256 * 1024, 1);
    assert(scratch);
    pack_boundary(scratch);
    reduce_ties(scratch);
    free(scratch);
    puts("C18B signed INT21 boundaries and Q0.8 RNE reducer PASS");
    return 0;
}
