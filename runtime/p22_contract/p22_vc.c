#include "p22_vc.h"

enum { Q16 = 1 << 16, Q24 = 1 << 24, BOUND = 1 << 26, EPS_Q32 = 4295 };

static uint32_t u32(const uint8_t *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 |
           (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static int32_t s32(const uint8_t *p)
{
    const uint32_t x = u32(p);
    return x <= INT32_MAX ? (int32_t)x : -1 - (int32_t)(UINT32_MAX - x);
}

static void put32(uint8_t *p, uint32_t x)
{
    for (unsigned i = 0; i < 4; ++i)
        p[i] = (uint8_t)(x >> (8 * i));
}

static int32_t clamp(int64_t x)
{
    return x < -BOUND ? -BOUND : x > BOUND ? BOUND : (int32_t)x;
}

static int64_t rounded(int64_t x, uint64_t d)
{
    const uint64_t mag = x < 0 ? 0u - (uint64_t)x : (uint64_t)x;
    const int64_t v = (int64_t)((mag + d / 2) / d);
    return x < 0 ? -v : v;
}

static uint64_t isqrt(uint64_t x)
{
    uint64_t q = 0;
    for (uint64_t bit = UINT64_C(1) << 62; bit; bit >>= 2) {
        if (x >= q + bit) {
            x -= q + bit;
            q = (q >> 1) + bit;
        } else {
            q >>= 1;
        }
    }
    return q;
}

static int32_t scale(const int32_t *x, unsigned width)
{
    int32_t peak = 0;
    for (unsigned i = 0; i < width; ++i) {
        const int32_t mag = x[i] < 0 ? -x[i] : x[i];
        if (peak < mag)
            peak = mag;
    }
    const int32_t step = (peak + 63) / 127;
    return step ? step : 1;
}

static int8_t code(int32_t x, int32_t step)
{
    const int64_t q = rounded(x, (uint32_t)step);
    return q < -127 ? -127 : q > 127 ? 127 : (int8_t)q;
}

int32_t p22_quant(const int32_t *x, int8_t *out, unsigned width)
{
    const int32_t step = scale(x, width);
    for (unsigned i = 0; i < width; ++i)
        out[i] = code(x[i], step);
    return step;
}

void p22_rms_width(const int32_t *x, const uint8_t *gamma_le, unsigned width, int32_t *out)
{
    /* Exact floor(sum(x*x)/width) without overflowing 64 bits. The
       Phase 23 residual consumes all signed Q16.16; older paths are a subset. */
    uint64_t quotient = 0, remainder = 0;
    for (unsigned i = 0; i < width; ++i) {
        const uint64_t sq = (uint64_t)((int64_t)x[i] * x[i]);
        quotient += sq / width;
        remainder += sq % width;
    }
    const uint64_t root = isqrt(quotient + remainder / width + EPS_Q32);
    for (unsigned i = 0; i < width; ++i)
        out[i] = clamp(rounded((int64_t)x[i] * s32(gamma_le + 4 * i), root));
}

void p22_rms(const int32_t *x, const uint8_t *gamma_le, int32_t *out)
{
    p22_rms_width(x, gamma_le, P22_HIDDEN, out);
}

static uint32_t exp_neg(const uint8_t *table, uint32_t x)
{
    if (x >= (P22_LUT_WORDS - 1) * 256u)
        return 0;
    const unsigned i = x >> 8, f = x & 255;
    const uint64_t a = u32(table + 4 * i), b = u32(table + 4 * (i + 1));
    return (uint32_t)((a * (256 - f) + b * f + 128) >> 8);
}

void p22_swiglu(int32_t *gate, const int32_t *up, unsigned width, const uint8_t *exp_le)
{
    for (unsigned i = 0; i < width; ++i) {
        const int32_t x = gate[i];
        const uint32_t e = exp_neg(exp_le, (uint32_t)(x < 0 ? -x : x));
        const int64_t silu = rounded((int64_t)(x < 0 ? e : Q24) * x, Q24 + e);
        gate[i] = clamp(rounded(silu * up[i], Q16));
    }
}

void p22_rotate_width(int32_t *x, unsigned heads, unsigned dim, const uint8_t *cos_sin_le)
{
    const unsigned half = dim / 2;
    for (unsigned h = 0; h < heads; ++h, x += dim)
        for (unsigned i = 0; i < half; ++i) {
            const int32_t u = x[i], v = x[i + half];
            const int64_t c = s32(cos_sin_le + 8 * i), s = s32(cos_sin_le + 8 * i + 4);
            x[i] = clamp(rounded(c * u - s * v, Q16));
            x[i + half] = clamp(rounded(s * u + c * v, Q16));
        }
}

void p22_rotate(int32_t *x, unsigned heads, const uint8_t *cos_sin_le)
{
    p22_rotate_width(x, heads, P22_GROUP, cos_sin_le);
}

void p22_pack_kv8_width(const int32_t *x, unsigned dim, uint8_t *record)
{
    const int32_t step = scale(x, dim);
    for (unsigned i = 0; i < dim; ++i)
        record[i] = (uint8_t)code(x[i], step);
    put32(record + dim, (uint32_t)step);
}

void p22_pack_kv8(const int32_t *x, uint8_t *record)
{
    p22_pack_kv8_width(x, P22_GROUP, record);
}

static int signed_byte(uint8_t x)
{
    return (int)(x ^ 128u) - 128;
}

int p22_gqa_width(const int32_t *q, const uint8_t *cache, unsigned valid,
                  unsigned heads, unsigned dim, const uint8_t *exp_le, int32_t *out)
{
    if (!valid || valid > P22_CONTEXT ||
        !((heads == P22_HEADS && dim == 64) || (heads == 12 && dim == 128)))
        return -1;
    const unsigned record = dim + 4;
    const unsigned token_stride = 2 * P22_KV_HEADS * record;
    const int wide = dim == 128;
    const unsigned divisor = wide ? 741455u : 8u * Q16;
    int64_t scores[P22_CONTEXT];
    for (unsigned h = 0; h < heads; ++h, q += dim, out += dim) {
        const unsigned group = h / (heads / P22_KV_HEADS);
        int64_t max = INT64_MIN;
        for (unsigned start = 0; start < valid; start += P22_KV_TILE) {
            const unsigned end = valid - start > P22_KV_TILE ? start + P22_KV_TILE : valid;
            for (unsigned j = start; j < end; ++j) {
                const uint8_t *k = cache + j * token_stride + group * record;
                int64_t dot = 0;
                for (unsigned d = 0; d < dim; ++d)
                    dot += (int64_t)q[d] * signed_byte(k[d]);
                const int64_t score = rounded(dot * u32(k + dim), divisor);
                scores[j] = wide ? score : clamp(score);
                if (max < scores[j])
                    max = scores[j];
            }
        }
        uint64_t total = 0;
        int64_t mix[128] = {0};
        for (unsigned start = 0; start < valid; start += P22_KV_TILE) {
            const unsigned end = valid - start > P22_KV_TILE ? start + P22_KV_TILE : valid;
            for (unsigned j = start; j < end; ++j) {
                const uint8_t *v = cache + j * token_stride + (P22_KV_HEADS + group) * record;
                const uint64_t delta = (uint64_t)(max - scores[j]);
                const uint32_t coeff = delta < 16u * Q16 ? exp_neg(exp_le, (uint32_t)delta) : 0;
                const int64_t gain = (int64_t)coeff * u32(v + dim);
                total += coeff;
                for (unsigned d = 0; d < dim; ++d)
                    mix[d] += (int64_t)signed_byte(v[d]) * gain;
            }
        }
        for (unsigned d = 0; d < dim; ++d)
            out[d] = clamp(rounded(mix[d], total));
    }
    return 0;
}

int p22_gqa(const int32_t *q, const uint8_t *cache, unsigned valid,
            const uint8_t *exp_le, int32_t *out)
{
    return p22_gqa_width(q, cache, valid, P22_HEADS, P22_GROUP, exp_le, out);
}

void p22_top_init(p22_top *s)
{
    *s = (p22_top){{INT32_MIN, INT32_MIN}, {UINT32_MAX, UINT32_MAX}, 0};
}

int p22_top_push(p22_top *s, unsigned first, const int32_t *q16, unsigned count)
{
    if (first != s->next || first >= P22_VOCAB || !count ||
        count > P22_MAX_TILE || count > P22_VOCAB - first)
        return -1;
    for (unsigned i = 0; i < count; ++i) {
        const uint32_t id = first + i;
        for (unsigned k = 0; k < 2; ++k)
            if ((!k || (id != P22_STOP0 && id != P22_STOP1)) &&
                (q16[i] > s->score[k] || (q16[i] == s->score[k] && id < s->id[k]))) {
                s->score[k] = q16[i];
                s->id[k] = id;
            }
    }
    s->next += count;
    return 0;
}

int p22_top_finish(const p22_top *s, unsigned masked, uint32_t *id, uint8_t *debug16)
{
    if (s->next != P22_VOCAB || masked > 1)
        return -1;
    *id = s->id[masked];
    if (debug16)
        for (unsigned i = 0; i < 2; ++i) {
            put32(debug16 + i * 8, s->id[i]);
            put32(debug16 + i * 8 + 4, (uint32_t)s->score[i]);
        }
    return 0;
}
