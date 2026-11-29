/* G11B bindings of the Q16 model. Included after the grouped TC scheduler. */
#include "gpu/c20_g11b_layout.h"
#include "gpu/c20_g11b_words.h"

enum {
    C20_SHARED_READY = 0x1c8, C20_SHARED_PHASE = 0x1cc,
    C20_SLOTS = (1u << 6) | (1u << 7),
    C20_LOAD_SIGNAL = Z15_TMA_SIGNAL | (6u << 9),

    C20_STAGING = STAGE_DDR,
    C20_HEADER_DDR = STAGE_DDR + 0x34000,
    C20_META_DDR = STAGE_DDR + 0x34100,
};

static int g11b_select(c11b_z15 *d)
{
    const char *option = getenv("YSYX_GPU_OFFLOAD");
    const char *mode = getenv("YSYX_EXEC_MODE");
    const int forced = option && !strcmp(option, "on");
    if (option && strcmp(option, "auto") && strcmp(option, "on") && strcmp(option, "off")) {
        fputs("YSYX_GPU_OFFLOAD requires auto, on or off.\n", stderr);
        return -1;
    }
    if ((option && !strcmp(option, "off")) || (!forced && mode && strcmp(mode, "auto")))
        return 0;
    if (!d->cmdq || !d->c18_static || d->p19 || d->c19_coalesced || d->compact_readback) {
        if (forced)
            fputs("G11B offload requires static S3-H2 CMDQ.\n", stderr);
        return forced ? -1 : 0;
    }
    uint32_t caps;
    if (rd(d, Z15_CAP_FLAGS, &caps))
        return -1;
    const uint32_t required = Z15_CAP_CMDQ | Z15_CAP_P19A | Z15_CAP_GPU_G11B_WARPCORE;
    if ((caps & required) != required) {
        if (forced)
            fputs("G11B_UNSUPPORTED: GPU_G11B_WARPCORE bit 8 is clear.\n", stderr);
        return forced ? -1 : 0;
    }
    return 1;
}

static int g11b_prepare(c11b_z15 *d)
{
    static const struct { unsigned pc; const uint32_t *words; size_t bytes; } images[] = {
        {C20_NORM_PC, c20_norm_words, sizeof(c20_norm_words)},
        {C20_STATS_PC, c20_stats_words, sizeof(c20_stats_words)},
        {C20_SOFTMAX_PC, c20_softmax_words, sizeof(c20_softmax_words)},
        {C20_TOP_PC, c20_top_words, sizeof(c20_top_words)}
    };
    if (ready(d, 0, Z15_GPU_BUSY) || queue_flush(d))
        return -1;
    for (size_t k = 0; k < sizeof(images) / sizeof(images[0]); ++k) {
        if (images[k].pc + images[k].bytes > Z15_PROGRAM_BYTES)
            return -1;
        for (size_t i = 0; i < images[k].bytes / 4; ++i)
            if (wr(d, Z15_PROGRAM + images[k].pc + (unsigned)i * 4, images[k].words[i]))
                return -1;
    }
    d->g11b_startup_bytes = d->g11b_program_bytes;
    return error_reg(d);
}

static int g11b_launch(c11b_z15 *d, unsigned pc, unsigned lanes, unsigned wait, unsigned signal)
{
    const uint32_t job = (lanes << 16) | (1u << 15) | (wait << 12) | (1u << 31) | (signal << 28);
    return wr(d, Z15_GPU_PC, pc) || wr(d, Z15_GPU_JOB, job) || action(d, Z15_START_GPU);
}

static int g11b_begin(c11b_z15 *d, unsigned pc, unsigned lanes, uint32_t *phase)
{
    uint32_t ready_bits;
    if (queue_flush(d) || rd(d, C20_SHARED_READY, &ready_bits) || (ready_bits & C20_SLOTS) ||
        rd(d, C20_SHARED_PHASE, phase) || ready(d, 0, Z15_GPU_BUSY) ||
        g11b_launch(d, pc, lanes, 6, 7))
        return -1;
    return 0;
}

static int g11b_tma(c11b_z15 *d, unsigned ddr, unsigned sram, unsigned bytes, unsigned flags)
{
    return transfer_2d(d, ddr, sram, bytes, 1, bytes, flags);
}

static int g11b_produced(c11b_z15 *d, uint32_t before, unsigned signal, unsigned flipped)
{
    uint32_t slots, phase, gpu;
    if (queue_add(d, CMDQ_ZERO, Z15_TMA_STATUS, Z15_TMA_BUSY | Z15_TMA_FAULT) ||
        ready(d, 0, Z15_GPU_BUSY) || queue_flush(d) ||
        rd(d, C20_SHARED_READY, &slots) || (slots & C20_SLOTS) != (1u << signal) ||
        rd(d, C20_SHARED_PHASE, &phase) || ((phase ^ before) & C20_SLOTS) != flipped ||
        rd(d, Z15_GPU_SLOTS, &gpu) || (gpu & Z15_GPU_SLOT_FAULTS))
        return -1;
    return 0;
}

static int g11b_store(c11b_z15 *d, unsigned ddr, unsigned sram, unsigned bytes, unsigned slot)
{
    uint32_t slots;
    if (g11b_tma(d, ddr, sram, bytes, Z15_TMA_STORE | Z15_TMA_WAIT | (slot << 5)) ||
        queue_add(d, CMDQ_ZERO, Z15_TMA_STATUS, Z15_TMA_BUSY | Z15_TMA_FAULT) ||
        queue_flush(d) || rd(d, C20_SHARED_READY, &slots) || (slots & C20_SLOTS))
        return -1;
    return 0;
}

static void g11b_close(c11b_z15 *d)
{
    const ysyx_hal_t *raw = z15_dualhp_raw(d->hal);
    uint32_t slots;
    int rc = z15_session_drain(d->hal) || raw->mmio_read32(raw->ctx, C20_SHARED_READY, &slots);
    if (rc) {
        fputs("C20_G11B could not verify idle hardware during shutdown.\n", stderr);
    } else if (slots & C20_SLOTS) {
        z15_cmdq_plan *plan = z15_cmdq_create();
        if (plan)
            z15_cmdq_allow_p19(plan);
        z15_cmdq_stats stats;
        rc = !plan || z15_cmdq_add(plan, CMDQ_RESET, 6, 0) || z15_cmdq_add(plan, CMDQ_RESET, 7, 0) ||
             z15_cmdq_place_bounded(plan, d->queue_base, d->cache_floor) ||
             z15_cmdq_run(plan, raw, &stats) ||
             raw->mmio_read32(raw->ctx, C20_SHARED_READY, &slots) || (slots & C20_SLOTS);
        if (rc)
            fputs("C20_G11B failed to reset the session's shared slots.\n", stderr);
        z15_cmdq_destroy(plan);
    }
    if (!rc && z15_dualhp_interrupted())
        fputs("C20_G11B_SIGINT_DRAIN_PASS all idle and session slots empty\n", stderr);
    if (d->g11b_guard.close)
        d->g11b_guard.close(d->g11b_guard.ctx);
}

static int g11b_norm(void *ctx, const int32_t *hidden, const uint8_t *gamma,
                     int32_t *norm, int8_t *a8, int32_t *scale)
{
    c11b_z15 *d = ctx;
    const unsigned base = d->ring + C20_STAGING, meta = d->ring + C20_META_DDR;
    unsigned gamma_ddr;
    uint32_t phase;
    int32_t aligned[16];
    /* Each subrange of SRAM belongs to the same half. A8 stays at NPU_A
       for the first TC half and is spilled once to seed the second half. */
    if (resident_offset(d, gamma, C20_HIDDEN * 4u, &gamma_ddr) ||
        host_write(d, base, hidden, C20_HIDDEN * 4u) ||
        g11b_begin(d, C20_STATS_PC, 8, &phase) ||
        g11b_tma(d, gamma_ddr, C20_NORM_GAMMA, C20_HIDDEN * 4u, 0) ||
        g11b_tma(d, base, C20_NORM_IN, C20_HIDDEN * 4u, C20_LOAD_SIGNAL) ||
        g11b_produced(d, phase, 7, C20_SLOTS) ||
        g11b_launch(d, C20_NORM_PC, 16, 7, 6) ||
        g11b_produced(d, phase, 6, 1u << 7) ||
        g11b_store(d, meta, C20_NORM_SCALE, sizeof(aligned), 6) || dma(d, d->ring, C20_A8, C20_HIDDEN, 1) ||
        (norm && download(d, C20_NORM_Q16, base, norm, C20_HIDDEN * 4u)) ||
        host_read(d, meta, aligned, sizeof(aligned)) ||
        host_read(d, d->ring, a8, C20_HIDDEN))
        return -1;
    memcpy(scale, aligned, (C20_HIDDEN / 64u) * sizeof(*scale));
    d->g11b_a8_pending = 1;
    ++d->g11b_norm_jobs;
    return 0;
}

static int g11b_softmax(void *ctx, const uint8_t *table, int32_t *scores, unsigned count, uint64_t *totals)
{
    c11b_z15 *d = ctx;
    if (!count || count > C20_TOKENS)
        return -1;
    const unsigned bytes = ((count + 15u) & ~15u) * C20_HEADS * 4u;
    const unsigned base = d->ring + C20_STAGING, control = d->ring + C20_HEADER_DDR;
    const uint32_t shape[8] = {count};
    const unsigned lut_bytes = 4097u * 4u, lut_aligned = (lut_bytes + 31u) & ~31u;
    unsigned table_offset;
    uint32_t phase;
    if (resident_offset(d, table, lut_aligned, &table_offset) ||
        host_write(d, base, scores, bytes) || host_write(d, control, shape, sizeof(shape)) ||
        g11b_begin(d, C20_SOFTMAX_PC, 16, &phase) || g11b_tma(d, control, C20_HEADER, sizeof(shape), 0) ||
        g11b_tma(d, table_offset, C20_LUT, lut_aligned, 0) ||
        g11b_tma(d, base, C20_TILE, bytes, C20_LOAD_SIGNAL) ||
        g11b_produced(d, phase, 7, C20_SLOTS) || g11b_store(d, base, C20_TILE, bytes, 7) || host_read(d, base, scores, bytes) ||
        download(d, C20_SOFT_META, d->ring + C20_META_DDR, totals, 16u * sizeof(*totals)))
        return -1;
    ++d->g11b_softmax_jobs;
    return 0;
}

static int g11b_top(void *ctx, const int32_t *scores, unsigned picked[2])
{
    c11b_z15 *d = ctx;
    const unsigned base = d->ring + C20_STAGING, control = d->ring + C20_HEADER_DDR;
    const unsigned out = d->ring + C20_META_DDR;
    int32_t rank[8];
    for (unsigned first = 0; first < C20_MAX_VOCAB; first += C20_TILE_WORDS) {
        const unsigned left = C20_MAX_VOCAB - first;
        const unsigned count = left < C20_TILE_WORDS ? left : C20_TILE_WORDS;
        const uint32_t shape[8] = {count, first};
        uint32_t phase;
        if (host_write(d, base, scores + first, count * 4u) ||
            host_write(d, control, shape, sizeof(shape)) ||
            g11b_begin(d, C20_TOP_PC, 8, &phase) ||
            g11b_tma(d, control, C20_HEADER, sizeof(shape), 0) ||
            g11b_tma(d, base, C20_TILE, count * 4u, C20_LOAD_SIGNAL) ||
            g11b_produced(d, phase, 7, C20_SLOTS) || g11b_store(d, out, C20_TOP_RESULT, sizeof(rank), 7))
            return -1;
    }
    if (host_read(d, out, rank, sizeof(rank)) ||
        (uint32_t)rank[1] >= C20_MAX_VOCAB || (uint32_t)rank[3] >= C20_MAX_VOCAB)
        return -1;
    picked[0] = (unsigned)rank[1];
    picked[1] = (unsigned)rank[3];
    ++d->g11b_top_jobs;
    return 0;
}
