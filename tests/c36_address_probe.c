#include "../tools/c36/runner.h"
#include <assert.h>
#include <stdint.h>
#include <string.h>

static void word(uint8_t *a, size_t at, uint32_t v)
{
    for (unsigned i = 0; i < 4; ++i) a[at + i] = (uint8_t)(v >> (8 * i));
}

static uint32_t read_word(const uint8_t *a, size_t at)
{
    return (uint32_t)a[at] | (uint32_t)a[at + 1] << 8 |
           (uint32_t)a[at + 2] << 16 | (uint32_t)a[at + 3] << 24;
}

int main(void)
{
    const uint64_t low = UINT64_C(0x40000000), high = UINT64_C(0x800000000);
    const uint64_t span = UINT64_C(0x20000000);
    uint8_t src[C36_NPC_BYTES] = {0}, out[C36_NPC_BYTES];
    uint64_t limit;
    size_t n;
    assert(!c36_window(low, span, &limit) && limit == low + span - 1);
    assert(!c36_window(high, span * 3, &limit) && limit == high + span * 3 - 1);
    assert(c36_window(low, span + 4096, &limit));
    assert(c36_window(low + 1, span, &limit));
    assert(c36_window(low, 0, &limit));
    assert(c36_window(high, UINT64_MAX, &limit));

    /* Sparse STORE. Relocation may drop word 1 when the high DDR word is zero. */
    word(src, 1024, 1088);
    word(src, 1028, 1100);
    word(src, 1088, 0x60402);
    word(src, 1092, 0x1800);
    word(src, 1096, 8);
    assert(!c36_relocate(src, 1100, out, &n, low, span, 0x1800, 64, 0));
    assert(n == 1096 && read_word(out, 1028) == 1096);
    assert(read_word(out, 1088) == 0x40402 && read_word(out, 1092) == 0x40001800);
    assert(!c36_relocate(src, 1100, out, &n, high, span, 0x1800, 64, 0));
    assert(n == 1100 && read_word(out, 1096) == 8);
    assert(c36_relocate(src, 1100, out, &n, low, span, 0x1800, 63, 0));
    assert(c36_relocate(src, 1100, out, &n, low, span, 0x1840, 64, 0));
    assert(c36_relocate(src, 1096, out, &n, low, span, 0x1800, 64, 0));
    word(src, 1092, 0x20000000);
    assert(c36_relocate(src, 1100, out, &n, low, span, 0x1800, 64, 0));
    word(src, 1092, 0x1804);
    assert(c36_relocate(src, 1100, out, &n, low, span, 0x1800, 64, 0));
    word(src, 1088, 0x60405);
    assert(c36_relocate(src, 1100, out, &n, low, span, 0x1800, 64, 0));

    /* A descriptor's offset and length must fit even when the base fits. */
    memset(src, 0, sizeof(src));
    word(src, 1024, 1088);
    word(src, 1028, 1124);
    word(src, 1092, 0x1fffffc0);
    word(src, 1096, 8);
    assert(!c36_relocate(src, 1124, out, &n, low, span, 0x1800, 64, 0));
    word(src, 1096, 0x00400008);
    assert(c36_relocate(src, 1124, out, &n, low, span, 0x1800, 64, 0));
    word(src, 1096, 8);
    word(src, 1104, 0x40);
    assert(c36_relocate(src, 1124, out, &n, low, span, 0x1800, 64, 0));
    return 0;
}
