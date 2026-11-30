#ifndef C22_SFU_MODEL_H
#define C22_SFU_MODEL_H
#include <stdint.h>
#include "c22_sfu_rom.inc"

static inline uint32_t c22_sfu(unsigned index, unsigned phase, unsigned shift)
{
    const uint64_t packed = c22_rom[index];
    const uint32_t value = (uint32_t)(packed >> 19), slope = (uint32_t)packed & 0x7ffffu;
    const uint32_t q24 = value - ((slope * phase + 2048u) >> 12);
    const uint64_t guard = ((uint64_t)q24 << 9) >> shift;
    const uint64_t result = (guard >> 1) + (guard & 1u);
    return result > INT32_MAX ? INT32_MAX : (uint32_t)result;
}

static inline int32_t c22_silu_model(int32_t x)
{
    const uint32_t mag = x < 0 ? 0u - (uint32_t)x : (uint32_t)x;
    const uint32_t tail = mag >= 0x100000u ? 0u :
        c22_sfu(512 + (mag >> 12), mag & 4095u, 16);
    const uint32_t sig = x < 0 ? tail : 65536u - tail;
    const int64_t prod = (int64_t)x * sig;
    const int64_t floor = prod >> 16;
    const uint32_t rem = (uint32_t)prod & 65535u;
    return (int32_t)(floor + (rem > 32768u || (rem == 32768u && (floor & 1))));
}

static inline int32_t c22_swi_model(int32_t x, int32_t up)
{
    const int64_t prod = (int64_t)c22_silu_model(x) * up;
    const uint64_t mag = prod < 0 ? (uint64_t)-prod : (uint64_t)prod;
    const uint64_t shifted = (mag + 32768u) >> 16;
    const int32_t result = (shifted > (1u << 26)) ? (1 << 26) : (int32_t)shifted;
    return prod < 0 ? -result : result;
}

static inline uint32_t c22_exp_model(int32_t x)
{
    if (x >= 0)
        return 65536;
    if (x <= -262144)
        return x == -262144 ? 1200u : 0u;
    const unsigned mag = (unsigned)-x;
    return c22_sfu(mag >> 11, (mag & 2047u) << 1, 16);
}

static inline uint32_t c22_rcp_model(uint32_t x)
{
    if (!x || x > INT32_MAX)
        return 0;
    const unsigned shift = (unsigned)__builtin_clz(x);
    const uint32_t mantissa = (x << shift) >> 12 & 0x7ffffu;
    return c22_sfu(256u + (mantissa >> 12), mantissa & 4095u, 31 - shift);
}

static inline int32_t c22_sin_model(uint32_t phase)
{
    const uint32_t quarter = phase & 0x3fffffffu;
    const uint32_t fold = phase & 0x40000000u ? quarter : 0x40000000u - quarter;
    const int32_t value = fold >= 0x40000000u ? 0 :
        (int32_t)c22_sfu(384 + (fold >> 23), (fold >> 11) & 4095u, 16);
    return phase >> 31 ? -value : value;
}

static inline int32_t c22_q15_model(uint32_t phase)
{
    const int32_t value = (c22_sin_model(phase) + 1) >> 1;
    return value > 32767 ? 32767 : value;
}

#endif
