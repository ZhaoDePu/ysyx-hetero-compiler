#ifndef C22_ATTN_MODEL_H
#define C22_ATTN_MODEL_H
#include <stdint.h>
#include "sfu_model.h"

static inline int32_t c22_round_state(int64_t x, unsigned shift)
{
    const uint64_t mag = x < 0 ? (uint64_t)-x : (uint64_t)x;
    const uint64_t q = (mag + (UINT64_C(1) << (shift - 1))) >> shift;
    const int32_t value = q > (1u << 26) ? 1 << 26 : (int32_t)q;
    return x < 0 ? -value : value;
}

static inline void c22_head_model(const int32_t *q, const int32_t *k, const int32_t *v,
                                 unsigned length, unsigned stride, int32_t *out)
{
    int32_t peak = -(1 << 26);
    uint32_t total = 0;
    int64_t mix[64] = {0};
    for (unsigned p = 0; p < length; ++p) {
        int64_t dot = 0;
        for (unsigned d = 0; d < 64; ++d)
            dot += (int64_t)q[d] * k[p * stride + d];
        const int32_t score = c22_round_state(dot, 19);
        const int32_t next = peak > score ? peak : score;
        const uint32_t prior = c22_exp_model(peak - next);
        const uint32_t weight = c22_exp_model(score - next);
        total = (uint32_t)(((uint64_t)total * prior + 32768u) >> 16) + weight;
        peak = next;
        for (unsigned d = 0; d < 64; ++d)
            mix[d] = (mix[d] >> 16) * prior + (((uint32_t)mix[d] & 65535u) * prior >> 16) +
                     (int64_t)v[p * stride + d] * weight;
    }
    const uint32_t inv = c22_rcp_model(total);
    for (unsigned d = 0; d < 64; ++d)
        out[d] = c22_round_state(mix[d] * inv, 32);
}
#endif
