/* Included only into a scratch copy of the frozen C99 reference. */
#include "attn_model.h"
#include <math.h>

static void c22_rotate(int32_t *x, unsigned heads, unsigned pos)
{
    const double turn = 4294967296.0 / (2.0 * acos(-1.0));
    for (unsigned d = 0; d < 32; ++d) {
        const uint32_t frequency = (uint32_t)llround(turn * pow(1000000.0, -(double)d / 32.0));
        const uint32_t phase = pos * frequency;
        const int32_t c = c22_q15_model(phase + 0x40000000u), s = c22_q15_model(phase);
        for (unsigned h = 0; h < heads; ++h) {
            const unsigned a = h * 64 + d, b = a + 32;
            const int32_t u = x[a], v = x[b];
            x[a] = bounded(rounded((int64_t)c * u - (int64_t)s * v, 32768));
            x[b] = bounded(rounded((int64_t)s * u + (int64_t)c * v, 32768));
        }
    }
}

static int c22_attention(qwen_reference *m, const int32_t *keys, const int32_t *values)
{
    const unsigned per_kv = QWEN_HEADS / QWEN_KV_HEADS;
    for (unsigned head = 0; head < QWEN_HEADS; ++head) {
        const unsigned group = head / per_kv;
        c22_head_model(m->q + head * 64, keys + group * 64, values + group * 64,
                       m->position + 1, KV_WIDTH, m->mix + head * 64);
    }
    return 0;
}

static void c22_swiglu(int32_t *gate, const int32_t *up)
{
    for (unsigned i = 0; i < QWEN_INTER; ++i)
        gate[i] = c22_swi_model(gate[i], up[i]);
}
