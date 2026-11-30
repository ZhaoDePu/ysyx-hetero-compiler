#ifndef C22_LAYOUT_H
#define C22_LAYOUT_H

/* Offsets in one linear G12 window. The first 32 KiB can belong to a
 * C21B INT8 weight tile and is never accessed by these kernels. */
enum {
    C22_ARGS = 0x8000, C22_NL_IN = 0x8400, C22_NL_AUX = 0xd000,
    C22_NL_Q16 = 0x11c00, C22_A8 = 0x16800, C22_SCALE = 0x17b00,
    C22_STATS = 0x17c40, C22_PHASE = 0x17d00, C22_KV = 0x18000,
    C22_TOP_INPUT = 0x8400, C22_TOP_PARTIAL = 0x3b100,
    C22_TOP_RESULT = 0x3b500, C22_TOP_WORDS = 52000,
    C22_STACK = 0x3c000, C22_HIDDEN = 896, C22_INTER = 4864,
    C22_QKV_HEADS = 16, C22_KV_BYTES = 272, C22_WINDOW = 0x40000
};

enum {
    C22_NORM_STATS, C22_NORM_A8, C22_SWIGLU_A8,
    C22_ROPE, C22_APPEND, C22_ATTN, C22_TOP_SCAN, C22_TOP_MERGE, C22_NORM_MERGE
};
#endif
