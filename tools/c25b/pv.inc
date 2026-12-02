/* C25B PV only. Keep C25 signed Q16 scores, exp LUT, KV8 and graph. */
#include <math.h>

enum { BASE_PV = 0, FP32_PV = 1, BF16_PV = 2, SPLIT_PV = 3 };

static float bf16_round(float x)
{
    uint32_t bits;
    memcpy(&bits, &x, sizeof bits);
    bits = (bits + 32767u + ((bits >> 16) & 1u)) & 0xffff0000u;
    memcpy(&x, &bits, sizeof x);
    return x;
}

static unsigned pv_rne(float x)
{
    /* Nonnegative finite, x <= 65536. The tie-to-even rule matches VC FP32. */
    const unsigned floor_x = (unsigned)x;
    const float fraction = x - (float)floor_x;
    return floor_x + (fraction > 0.5f || (fraction == 0.5f && (floor_x & 1u)));
}

static void pv_block(const uint8_t *cache, unsigned valid, unsigned group, unsigned dim,
                     const uint32_t *coeff, uint64_t total, unsigned mode, int32_t *out)
{
    const unsigned record = dim + 4;
    const size_t stride = 4 * record;
    float float_mix[128] = {0};
    double mix[128] = {0};
    if (mode != SPLIT_PV) {
        for (unsigned j = 0; j < valid; ++j) {
            const uint8_t *v = cache + j * stride + (2 + group) * record;
            float p = (float)coeff[j] / (float)total;
            if (mode == BF16_PV)
                p = bf16_round(p);
            const float gain = p * (float)u32(v + dim);
            for (unsigned d = 0; d < dim; ++d)
                float_mix[d] += gain * (float)signed_byte(v[d]);
        }
        for (unsigned d = 0; d < dim; ++d)
            out[d] = clamp((int64_t)roundf(float_mix[d]));
        return;
    }
    for (unsigned first = 0; first < valid; first += 128) {
        const unsigned count = valid - first < 128 ? valid - first : 128;
        float gain[128], peak = 0;
        for (unsigned j = 0; j < count; ++j) {
            const uint8_t *v = cache + (first + j) * stride + (2 + group) * record;
            gain[j] = (float)((uint64_t)coeff[first + j] * u32(v + dim));
            if (gain[j] > peak)
                peak = gain[j];
        }
        if (!peak)
            continue;
        int exp;
        (void)frexpf(peak, &exp);
        float inv = ldexpf(1.0f, 16 - exp);
        if (pv_rne(peak * inv) > UINT16_MAX)
            inv *= 0.5f;
        int32_t high[128] = {0}, low[128] = {0}, vsum[128] = {0};
        for (unsigned j = 0; j < count; ++j) {
            const uint8_t *v = cache + (first + j) * stride + (2 + group) * record;
            const unsigned q = pv_rne(gain[j] * inv);
            const int hi = (int)(q >> 8) - 128;
            const int lo = (int)(q & 255u) - 128;
            for (unsigned d = 0; d < dim; ++d) {
                const int code = signed_byte(v[d]);
                high[d] += hi * code;
                low[d] += lo * code;
                vsum[d] += code;
            }
        }
        const double step = 1.0 / (double)inv;
        for (unsigned d = 0; d < dim; ++d) {
            const int64_t dot = (int64_t)high[d] * 256 + low[d] + (int64_t)32896 * vsum[d];
            mix[d] += (double)dot * step;
        }
    }
    for (unsigned d = 0; d < dim; ++d)
        out[d] = clamp((int64_t)round(mix[d] / (double)total));
}
