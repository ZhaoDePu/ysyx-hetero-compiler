#ifndef YSYX_P21A_EPILOGUE_H
#define YSYX_P21A_EPILOGUE_H

#include <limits.h>
#include <stdint.h>

enum {
    P21A_TILE = 128, P21A_GROUP = 64, P21A_MAX_GROUPS = 76,
    P21A_BOUND = 1 << 26, P21A_STOP0 = 151643, P21A_STOP1 = 151645,
    P21A_MAX_A = (P21A_BOUND + 63) / 127
};

static inline uint64_t p21a_magnitude(int64_t x)
{
    return x < 0 ? 0u - (uint64_t)x : (uint64_t)x;
}

static inline int64_t p21a_rne(int64_t x, unsigned shift)
{
    if (!shift)
        return x;
    const uint64_t m = p21a_magnitude(x);
    const uint64_t half = UINT64_C(1) << (shift - 1);
    const uint64_t q = m >> shift, r = m & ((half << 1) - 1u);
    const int64_t nearest = (int64_t)(q + (r > half || (r == half && (q & 1u))));
    return x < 0 ? -nearest : nearest;
}

static inline int32_t p21a_clamp(int64_t x)
{
    return x < -P21A_BOUND ? -P21A_BOUND : x > P21A_BOUND ? P21A_BOUND : (int32_t)x;
}

/* Exact signed round-half-away. Split before multiplying by A16 so
 * the full 72-bit signed product is never needed in the portable C model. */
static inline int64_t p21a_group_term(int32_t dot, uint32_t w24, uint32_t a16)
{
    const uint64_t p = p21a_magnitude(dot) * w24;
    const uint64_t low = ((p & UINT64_C(0xffffff)) * a16 + UINT64_C(0x800000)) >> 24;
    const int64_t value = (int64_t)((p >> 24) * a16 + low);
    return dot < 0 ? -value : value;
}

static inline unsigned p21a_exponent(uint64_t gain)
{
    unsigned e = 0;
    for (uint64_t rest = gain ? gain - 1 : 0; rest; rest >>= 1)
        ++e;
    return e;
}

static inline unsigned p21a_coefficient(uint64_t gain, unsigned e, unsigned pass)
{
    return (unsigned)p21a_rne((int64_t)(gain << (pass ? 4u : 8u)), e);
}

static inline int32_t p21a_block16_term(int32_t dot, unsigned coefficient)
{
    return (int32_t)p21a_rne((int64_t)dot * coefficient, 8);
}

static inline int32_t p21a_block16_q16(int32_t sum, uint32_t equalizer, unsigned e)
{
    const int64_t p = (int64_t)sum * equalizer;
    return p21a_clamp(e <= 40 ? p21a_rne(p, 40 - e) : p * (INT64_C(1) << (e - 40)));
}

typedef struct {
    int32_t value[2];
    uint32_t id[2];
} p21a_top1;

static inline void p21a_top1_add(p21a_top1 *top, int32_t value, uint32_t id)
{
    const unsigned modes = id == P21A_STOP0 || id == P21A_STOP1 ? 1u : 2u;
    for (unsigned i = 0; i < modes; ++i)
        if (top->id[i] == UINT32_MAX || value > top->value[i] ||
            (value == top->value[i] && id < top->id[i])) {
            top->value[i] = value;
            top->id[i] = id;
        }
}

#endif
