/* Simulation-only, deterministic legal KV8 history for cross-tile coverage. */
#include "z15_p22.h"
#include "z15_regs.h"

int c22_rtl_seed(qwen_reference *gold, qwen_reference *sim, const ysyx_hal_t *hal,
                 unsigned count)
{
    if (!gold || !sim || !hal || !sim->c12_device.p22_fused || gold->position ||
        sim->position || gold->kv_bits != 8 || sim->kv_bits != 8 ||
        count >= gold->context || count >= sim->context)
        return -1;
    const unsigned ddr = ((unsigned)sim->bytes + 4095u) & ~4095u;
    const size_t prefix = (size_t)count * Z15_P22_KV_RECORD;
    const size_t stride = (size_t)gold->context * Z15_P22_KV_RECORD;
    uint32_t rng = 91;
    for (unsigned l = 0; l < QWEN_LAYERS; ++l) {
        uint8_t *layer = gold->packed_kv + l * stride;
        for (unsigned pos = 0; pos < count; ++pos)
            for (unsigned head = 0; head < 2 * QWEN_KV_HEADS; ++head) {
                int32_t q16[QWEN_HEAD_DIM];
                for (unsigned i = 0; i < QWEN_HEAD_DIM; ++i) {
                    rng = rng * UINT32_C(1664525) + UINT32_C(1013904223);
                    q16[i] = (int32_t)(rng >> 16) - 32768;
                }
                c12_cache_pack(layer + pos * Z15_P22_KV_RECORD + head * 68u, q16, 8);
            }
        const uint32_t dst = ddr + l * Z15_P22_CONTEXT * Z15_P22_KV_RECORD;
        if (hal->ddr_write(hal->ctx, dst, layer, prefix) ||
            hal->cache_sync(hal->ctx, dst, prefix, YSYX_SYNC_FOR_DEVICE))
            return -1;
    }
    gold->position = sim->position = count;
    return 0;
}
