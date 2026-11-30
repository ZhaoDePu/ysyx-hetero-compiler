#define _POSIX_C_SOURCE 200809L
#include "z15_p22.h"
#include "c11b_qwen_z15_cmdq.h"
#include "c18c_profile.h"

#include "c12_qwen_ref.h"
#include "z15_regs.h"
#include "z15_dualhp.h"

#include <inttypes.h>
#include <sched.h>
#include <stdlib.h>
#include <string.h>

#include "c11b_rope_words.h"


enum {
    RING = 16 * 1024 * 1024, RESIDUAL_RING = 10 * 1024 * 1024, MAX_INPUT = QWEN_INTER, MAX_OUTPUT = 4864, PANEL = C16_GROUPED_COLS,
    EXPANDED = 8192, MAX_EXPANDED = QWEN_HIDDEN * QWEN_INTER,
    GEMM_OUTPUT = 8192 + MAX_EXPANDED, VECTOR_OUTPUT = 24576,
    STAGE_DDR = 8 * 1024 * 1024, CACHE_DDR = STAGE_DDR + 65536,
    A = 0, B = 0x2000, C = 0x6000, MID = 0x4000,
    NPU_A = 0x200, NPU_B = 0x1000, NPU_C = 0x11000,
    KEY = 0x20000, HEAD_CACHE = C11B_PITCH * QWEN_HEAD_DIM,
    AQ = 0x1000, AV = 0x1200, AS = 0xd0000, AP = 0xd0400, AO = 0xd0800,
    POLL = 16777216, V3_VERSION = 0x0120, V3_DMA_CYCLES = 0x0100,
    V3_DMA_COMPUTE = 0x0108, V3_DMA_TRANSACTIONS = 0x0110,
    V3_ACTIVATION_PACKED = 0x1800,
    P17_WEIGHT_CONFIG = 0xd0, P17_KV_CONFIG = 0xd4, P17_SIGNED_W4 = 1
};

typedef struct { uint32_t reg, value; } word;

typedef struct {
    const word *words;
    size_t count;
    uint32_t action;
} valence_cmd_batch_t;

enum {
    C18_CACHE_ENTRIES = QWEN_LAYERS * 7 + 10,
    C18_REPACK_SLOTS = QWEN_LAYERS * 4,
    C18_QUEUE_GUARD = 512 * 1024,
    C18_TRANSIENT_RESERVE = CMDQ_LIMIT * 8
};

typedef struct {
    unsigned kind, k, group, n, a8_local, weights[4], shape[4];
} static_key;

typedef struct {
    static_key key;
    z15_cmdq_plan *plan;
    uint64_t dma_bytes;
    uint32_t dma_moves;
} static_entry;

struct c11b_z15 {
    const ysyx_hal_t *hal;
    ysyx_hal_t g11b_guard;
    c11b_ops ops;
    uint32_t ring;
    uint64_t vpu_ticks, dma_bytes, expanded_bytes, ddr_peak;
    uint32_t dma_moves;
    int profile_enabled;
    int failed, rope_resident, residual_resident, reduce_resident, pipeline, turbo;
    int8_t *expanded;
    valence_target target;
    const uint8_t *resident_image;
    size_t resident_bytes;
    valence_submission_stats submissions;
    int cmdq, p19, c19_coalesced, p21a, g11b, g11b_a8_pending, a8_local, c17_head, queue_pending, c18_static, recording, compact_readback;
    uint32_t cache_floor;
    unsigned cache_count, repack_count, repacked[C18_REPACK_SLOTS];
    static_entry plans[C18_CACHE_ENTRIES];
    uint64_t record_dma_bytes;
    uint64_t g11b_program_bytes, g11b_startup_bytes, g11b_norm_jobs, g11b_softmax_jobs, g11b_top_jobs;
    uint32_t record_dma_moves;
    uint8_t *repack_buffer;
    uint32_t queue_base;
    unsigned capabilities;
    int p22_link, p22_chat, p22_b, p22_tri_weights;
    uint32_t p22_kv, p22_meta, transient_reserve;
    unsigned p21a_meta_count, p21a_meta_used;
    struct { unsigned weights, offset; } p21a_meta[2 * QWEN_LAYERS];
    z15_cmdq_plan *queue;
    struct c22_fused *fused;
    z15_cmdq_stats queued;
    uint32_t config_values[P17_WEIGHT_CONFIG / 4 + 1];
    uint8_t config_known[P17_WEIGHT_CONFIG / 4 + 1];
};

static int queue_open(c11b_z15 *d)
{
    if (!d->queue) {
        d->queue = z15_cmdq_create();
        if (d->queue && (d->p19 || d->g11b || d->p21a))
            z15_cmdq_allow_p19(d->queue);
        if (d->queue && d->p21a)
            z15_cmdq_allow_p21a(d->queue);
        if (d->queue && d->p22_link && z15_cmdq_allow_p22_link(d->queue, d->capabilities)) {
            z15_cmdq_destroy(d->queue);
            d->queue = NULL;
        }
    }
    return d->queue ? 0 : -1;
}

static int queue_add(c11b_z15 *d, z15_cmdq_op op, uint32_t reg, uint32_t value)
{
    if (queue_open(d) || z15_cmdq_add(d->queue, op, reg, value)) {
        d->failed = 1;
        return -1;
    }
    d->queue_pending = 1;
    return 0;
}

static int run_queue(c11b_z15 *d, z15_cmdq_plan *plan)
{
    z15_cmdq_stats stats = {0};
    const uint64_t begin = c18c_stamp(d->profile_enabled);
    int rc = z15_cmdq_run(plan, d->hal, &stats);
    c18c_add(&d->submissions.cmdq_ns, begin);
    if (!rc && (d->p19 || d->g11b || d->p21a)) {
        uint32_t code = 0;
        rc = d->hal->mmio_read32(d->hal->ctx, Z15_TMA_ERR, &code) || code;
        ++stats.reads;
        if (rc)
            fprintf(stderr, "Phase 19A TMA_ERR_CODE=%" PRIu32 "\n", code);
    }
    d->queued.starts += stats.starts;
    d->queued.commands += stats.commands;
    d->queued.cycles += stats.cycles;
    d->queued.upload_bytes += stats.upload_bytes;
    d->queued.reads += stats.reads;
    d->queued.writes += stats.writes;
    d->submissions.mmio_writes += stats.writes;
    d->submissions.doorbells += stats.starts;
    if (d->ddr_peak < stats.ddr_end)
        d->ddr_peak = stats.ddr_end;
    if (rc)
        z15_cmdq_report(stderr, &stats);
    d->failed = rc;
    return rc ? -1 : 0;
}

static int queue_flush(c11b_z15 *d)
{
    if (d->failed)
        return -1;
    if (!d->queue_pending)
        return 0;
    const int keep = d->recording &&
        !z15_cmdq_place_tail(d->queue, d->queue_base + d->transient_reserve, &d->cache_floor);
    if (!keep && z15_cmdq_place_bounded(d->queue, d->queue_base, d->cache_floor)) {
        d->failed = 1;
        return -1;
    }
    const int rc = run_queue(d, d->queue);
    if (keep && !rc) {
        static_entry *entry = d->plans + d->cache_count++;
        entry->plan = d->queue;
        entry->dma_bytes = d->dma_bytes - d->record_dma_bytes;
        entry->dma_moves = d->dma_moves - d->record_dma_moves;
        z15_cmdq_discard_uploaded_bytes(d->queue);
        d->queue = NULL;
    } else {
        z15_cmdq_reset(d->queue);
    }
    if (d->recording)
        memset(d->config_known, 0, sizeof(d->config_known));
    d->recording = d->queue_pending = 0;
    return rc;
}

static int cached_start(c11b_z15 *d, const static_key *key)
{
    if (!d->c18_static)
        return 0;
    for (unsigned i = 0; i < d->cache_count; ++i) {
        static_entry *entry = d->plans + i;
        if (memcmp(&entry->key, key, sizeof(*key)))
            continue;
        memset(d->config_known, 0, sizeof(d->config_known));
        if (run_queue(d, entry->plan))
            return -1;
        d->dma_bytes += entry->dma_bytes;
        d->dma_moves += entry->dma_moves;
        return 1;
    }
    if (d->cache_count < (d->p21a ? C18_CACHE_ENTRIES : QWEN_LAYERS * 5 + 10)) {
        memset(d->config_known, 0, sizeof(d->config_known));
        d->plans[d->cache_count].key = *key;
        d->record_dma_bytes = d->dma_bytes;
        d->record_dma_moves = d->dma_moves;
        d->recording = 1;
    }
    return 0;
}

static int bad(void *ctx)
{
    return ((c11b_z15 *)ctx)->failed;
}

static int rd(c11b_z15 *d, uint32_t reg, uint32_t *x)
{
    ++d->queued.reads;
    if (d->failed || d->hal->mmio_read32(d->hal->ctx, reg, x)) {
        d->failed = 1;
        return -1;
    }
    return 0;
}

static int wr(c11b_z15 *d, uint32_t reg, uint32_t x)
{
    const int record = d->cmdq && reg < Z15_PROGRAM;
    if (d->failed ||
        (record ? queue_add(d, CMDQ_WRITE, reg, x) :
                  queue_flush(d) || d->hal->mmio_write32(d->hal->ctx, reg, x))) {
        d->failed = 1;
        return -1;
    }
    if (d->target == VALENCE_P17 && reg <= P17_WEIGHT_CONFIG) {
        d->config_known[reg / 4] = 1;
        d->config_values[reg / 4] = x;
    }
    d->submissions.mmio_writes += !record;
    d->queued.writes += !record;
    if (d->g11b && reg >= Z15_PROGRAM && reg - Z15_PROGRAM < Z15_PROGRAM_BYTES)
        d->g11b_program_bytes += 4;
    return 0;
}

static int error_reg(c11b_z15 *d)
{
    if (d->queue_pending)
        return 0;
    uint32_t err;
    if (rd(d, Z15_ERROR, &err) || err) {
        d->failed = 1;
        return -1;
    }
    return 0;
}

static int action(c11b_z15 *d, unsigned bit)
{
    if (wr(d, Z15_CTRL, bit))
        return -1;
    d->submissions.doorbells += !d->cmdq;
    return error_reg(d);
}

static int ready(c11b_z15 *d, unsigned require, unsigned busy)
{
    if (d->cmdq)
        return (require && queue_add(d, CMDQ_ONE, Z15_STATUS, require)) ||
               (busy && queue_add(d, CMDQ_ZERO, Z15_STATUS, busy));
    for (unsigned i = 0; i < POLL; ++i) {
        uint32_t v;
        if (rd(d, Z15_STATUS, &v) || (v & Z15_HAS_ERROR) || !(v & Z15_LOCKED))
            break;
        if ((v & require) == require && !(v & busy))
            return error_reg(d);
        if (!d->hal->observe && (i & 1023u) == 1023u)
            (void)sched_yield();
    }
    d->failed = 1;
    return -1;
}

static int ticks(c11b_z15 *d, unsigned reg, uint64_t *value)
{
    if (queue_flush(d))
        return -1;
    for (unsigned i = 0; i < 8; ++i) {
        uint32_t a, lo, b;
        if (rd(d, reg + 4, &a) || rd(d, reg, &lo) || rd(d, reg + 4, &b))
            return -1;
        if (a == b) {
            *value = (uint64_t)a << 32 | lo;
            return 0;
        }
    }
    d->failed = 1;
    return -1;
}

static int host_sync(c11b_z15 *d, unsigned where, size_t bytes, int direction)
{
    const uint64_t begin = c18c_stamp(d->profile_enabled);
    const int rc = d->hal->cache_sync(d->hal->ctx, where, bytes, direction);
    c18c_add(&d->submissions.cache_sync_ns, begin);
    return rc;
}

static int host_write(c11b_z15 *d, unsigned where, const void *data, size_t bytes)
{
    if (queue_flush(d) || where > Z15_POOL_SIZE || bytes > Z15_POOL_SIZE - where)
        goto failed;
    const uint64_t begin = c18c_stamp(d->profile_enabled);
    const int rc = d->hal->ddr_write(d->hal->ctx, where, data, bytes);
    c18c_add(&d->submissions.ddr_write_ns, begin);
    if (rc || host_sync(d, where, bytes, YSYX_SYNC_FOR_DEVICE))
        goto failed;
    ++d->submissions.host_writes;
    d->submissions.host_write_bytes += bytes;
    if ((uint64_t)where + bytes > d->ddr_peak)
        d->ddr_peak = (uint64_t)where + bytes;
    return 0;

failed:
    d->failed = 1;
    return -1;
}

static int host_read_as(c11b_z15 *d, unsigned where, void *data, size_t bytes,
                        enum valence_read_kind kind)
{
    if (queue_flush(d) || where > Z15_POOL_SIZE || bytes > Z15_POOL_SIZE - where ||
        host_sync(d, where, bytes, YSYX_SYNC_FOR_HOST))
        goto failed;
    const uint64_t begin = c18c_stamp(d->profile_enabled);
    const int rc = d->hal->ddr_read(d->hal->ctx, where, data, bytes);
    c18c_add(&d->submissions.ddr_read_ns, begin);
    if (rc)
        goto failed;
    ++d->submissions.host_reads;
    ++d->submissions.read_calls[kind];
    d->submissions.read_bytes[kind] += bytes;
    return 0;

failed:
    d->failed = 1;
    return -1;
}

static int host_read(c11b_z15 *d, unsigned where, void *data, size_t bytes)
{
    return host_read_as(d, where, data, bytes, VALENCE_READ_OTHER);
}

static int submit_batch(c11b_z15 *d, const valence_cmd_batch_t *batch)
{
    /* Callers pass only passive DMA and GEMM descriptor registers.
       Table writes, program writes and doorbells always reach MMIO. */
    ++d->submissions.batches;
    d->submissions.descriptor_words += batch->count;
    for (size_t i = 0; i < batch->count; ++i) {
        const word w = batch->words[i];
        const unsigned slot = w.reg / 4;
        if (d->target == VALENCE_P17 && d->config_known[slot] && d->config_values[slot] == w.value)
            continue;
        if (wr(d, w.reg, w.value))
            return -1;
    }
    return action(d, batch->action);
}

static int dma_begin(c11b_z15 *d, unsigned offset, unsigned sram, unsigned bytes, int store)
{
    if (!bytes || ((offset | sram | bytes) & 31u) || offset >= Z15_POOL_SIZE ||
        bytes > Z15_POOL_SIZE - offset || sram >= Z15_SCRATCH_SIZE ||
        bytes > Z15_SCRATCH_SIZE - sram || (sram >> 20) != ((sram + bytes - 1) >> 20)) {
        d->failed = 1;
        return -1;
    }
    const word desc[] = {
        {Z15_DMA_BASE, Z15_POOL_BASE}, {Z15_DMA_OFFSET, offset}, {Z15_DMA_SCRATCH, sram},
        {Z15_DMA_BYTES, bytes}, {Z15_DMA_FLAGS, 2u | (unsigned)store}
    };
    const valence_cmd_batch_t batch = {desc, sizeof(desc) / sizeof(desc[0]), Z15_START_DMA};
    /* All CPU-owned writes are released in host_write and at CMDQ
       upload. PL-to-PL transfers never acquire CPU ownership. */
    if (ready(d, 0, Z15_DMA_BUSY) || submit_batch(d, &batch))
        return -1;
    d->dma_bytes += bytes;
    ++d->dma_moves;
    if (store && (uint64_t)offset + bytes > d->ddr_peak)
        d->ddr_peak = (uint64_t)offset + bytes;
    return 0;
}

static int dma(c11b_z15 *d, unsigned offset, unsigned sram, unsigned bytes, int store)
{
    return dma_begin(d, offset, sram, bytes, store) || ready(d, Z15_DMA_DONE, Z15_DMA_BUSY);
}

static int upload(c11b_z15 *d, unsigned sram, unsigned ddr, const void *data, unsigned bytes)
{
    return host_write(d, ddr, data, bytes) || dma(d, ddr, sram, bytes, 0);
}

static int download(c11b_z15 *d, unsigned sram, unsigned ddr, void *data, unsigned bytes)
{
    return dma(d, ddr, sram, bytes, 1) || host_read(d, ddr, data, bytes);
}

static int config(c11b_z15 *d, const word *words, size_t count)
{
    for (size_t i = 0; i < count; ++i)
        if (wr(d, words[i].reg, words[i].value))
            return -1;
    return 0;
}

static int gemm_at(c11b_z15 *d, unsigned a, unsigned b, unsigned c,
                   unsigned rows, unsigned n, unsigned group, unsigned packed_w4)
{
    const word desc[] = {
        {Z15_NPU_DIMS, rows | n << 16}, {Z15_NPU_K, group | group << 16},
        {Z15_NPU_A, a}, {Z15_NPU_B, b}, {Z15_NPU_C, c},
        {Z15_NPU_BIAS, 0}, {Z15_NPU_FLAGS, 0}, {Z15_NPU_SHAPE, 0},
        {Z15_NPU_SLICE, 0}, {Z15_NPU_PARTIAL, 0}, {P17_WEIGHT_CONFIG, packed_w4}
    };
    const valence_cmd_batch_t batch = {desc, sizeof(desc) / sizeof(desc[0]) -
                                      (d->target == VALENCE_STEP2), Z15_START_NPU};
    return ready(d, 0, Z15_NPU_BUSY) || submit_batch(d, &batch);
}

static void widen(int8_t *out, const uint8_t *packed, size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        unsigned v = packed[i];
        out[2 * i] = (int8_t)((int)((v & 15u) ^ 8u) - 8);
        out[2 * i + 1] = (int8_t)((int)((v >> 4) ^ 8u) - 8);
    }
}

typedef struct { unsigned block, group, width, sram; } tile;

static tile tensor_tile(unsigned ordinal, unsigned channels)
{
    const unsigned tiles = (channels + PANEL - 1) / PANEL;
    const unsigned column = (ordinal % tiles) * PANEL;
    const unsigned group = ordinal / tiles;
    unsigned width = channels - column;
    if (width > PANEL)
        width = PANEL;
    return (tile){group * channels + column, group, width, (ordinal & 1u) * Z15_HALF_BYTES};
}

static int prepare_tile(c11b_z15 *d, unsigned a, unsigned b, tile t, unsigned group,
                        unsigned row_bytes, unsigned channels, unsigned weight_stride, unsigned rows,
                        int resident_a)
{
    return (!resident_a && dma(d, a + t.group * group * rows, t.sram + NPU_A, group * rows, 0)) ||
           dma(d, b + (t.group * weight_stride + t.block % channels) * row_bytes, t.sram + NPU_B, t.width * row_bytes, 0);
}

static int store_tile(c11b_z15 *d, unsigned output, tile t, unsigned rows)
{
    return dma(d, output + t.block * 4u * rows, t.sram + NPU_C, t.width * 4u * rows, 1);
}

static int launch_tile(c11b_z15 *d, tile t, unsigned rows, unsigned group,
                       int resident_a, unsigned packed_w4)
{
    const unsigned a = t.sram + NPU_A + (resident_a ? t.group * group * rows : 0);
    return gemm_at(d, a, t.sram + NPU_B, t.sram + NPU_C, rows, t.width, group, packed_w4);
}

typedef struct {
    unsigned col, width, group_first, groups, half, b, c;
} tma_tile;

enum { C18_TMA_B = 0x2000, TMA_PANEL = 2 * PANEL };

static tma_tile tma_geometry(unsigned ordinal, unsigned n, unsigned groups,
                            unsigned group_limit, unsigned weight_bytes)
{
    const unsigned column_tiles = (n + TMA_PANEL - 1) / TMA_PANEL;
    tma_tile t = {.col = ordinal % column_tiles * TMA_PANEL,
                  .group_first = ordinal / column_tiles * group_limit, .half = ordinal & 1u};
    t.width = n - t.col < TMA_PANEL ? n - t.col : TMA_PANEL;
    t.groups = groups - t.group_first < group_limit ? groups - t.group_first : group_limit;
    t.b = t.half * Z15_HALF_BYTES + C18_TMA_B;
    t.c = t.b + t.groups * t.width * weight_bytes;
    return t;
}

static int transfer_2d(c11b_z15 *d, unsigned ddr, unsigned sram, unsigned bytes, unsigned rows,
                       unsigned ddr_stride, unsigned flags)
{
    const uint64_t end = (uint64_t)ddr + (uint64_t)(rows - 1u) * ddr_stride + bytes;
    const uint64_t scratch_end = (uint64_t)sram + (uint64_t)bytes * rows;
    if (!rows || rows > 65535u || !bytes || bytes > ddr_stride || end > Z15_POOL_SIZE ||
        scratch_end > Z15_SCRATCH_SIZE || (ddr | sram | bytes | ddr_stride) & 31u ||
        sram / Z15_HALF_BYTES != (scratch_end - 1u) / Z15_HALF_BYTES)
        return -1;
    const word desc[] = {
        {Z15_TMA_DDR, Z15_POOL_BASE + ddr}, {Z15_TMA_SRAM, sram}, {Z15_TMA_BYTES, bytes},
        {Z15_TMA_ROWS, rows}, {Z15_TMA_DDR_STRIDE, ddr_stride}, {Z15_TMA_SRAM_STRIDE, bytes},
        {Z15_TMA_CTRL, Z15_TMA_START | flags}
    };
    if (queue_add(d, CMDQ_ZERO, Z15_TMA_STATUS, Z15_TMA_BUSY | Z15_TMA_FAULT) ||
        config(d, desc, sizeof(desc) / sizeof(*desc)))
        return -1;
    ++d->dma_moves;
    d->dma_bytes += (uint64_t)bytes * rows;
    return 0;
}

static int tma_prefetch(c11b_z15 *d, tma_tile t, unsigned weights, unsigned stride, unsigned row_bytes)
{
    return transfer_2d(d, weights + (t.group_first * stride + t.col) * row_bytes,
                       t.b, t.width * row_bytes, t.groups, stride * row_bytes,
                       Z15_TMA_SIGNAL | t.half << 9);
}

static int schedule_tma(c11b_z15 *d, unsigned stage, unsigned weights, unsigned output,
                        unsigned n, unsigned k, unsigned group, unsigned packed_w4, unsigned stride)
{
    const unsigned row_bytes = packed_w4 ? group / 2 : group;
    const unsigned groups = k / group, max_width = n < TMA_PANEL ? n : TMA_PANEL;
    const unsigned group_limit = (Z15_HALF_BYTES - C18_TMA_B) / (max_width * (row_bytes + 4));
    if (!group_limit || k > C18_TMA_B - NPU_A)
        return -1;
    const unsigned tiles = ((n + TMA_PANEL - 1) / TMA_PANEL) * ((groups + group_limit - 1) / group_limit);
    if (dma(d, stage, NPU_A, k, 0) ||
        (tiles > 1 && dma(d, stage, Z15_HALF_BYTES + NPU_A, k, 0)))
        return -1;
    for (unsigned i = 0; i < 4; ++i)
        if (queue_add(d, CMDQ_RESET, i, 0))
            return -1;
    if (tma_prefetch(d, tma_geometry(0, n, groups, group_limit, row_bytes), weights, stride, row_bytes))
        return -1;
    for (unsigned i = 0; i < tiles; ++i) {
        const tma_tile t = tma_geometry(i, n, groups, group_limit, row_bytes);
        if (queue_add(d, CMDQ_CONSUME, t.half, 0))
            return -1;
        for (unsigned g = 0; g < t.groups; ++g) {
            const unsigned a = t.half * Z15_HALF_BYTES + NPU_A + (t.group_first + g) * group;
            for (unsigned col = 0; col < t.width; col += PANEL) {
                const unsigned width = t.width - col < PANEL ? t.width - col : PANEL;
                const int first = !g && !col;
                const int last = g + 1 == t.groups && col + width == t.width;
                if ((first || last) &&
                    (ready(d, 0, Z15_NPU_BUSY) || wr(d, Z15_NPU_BIND, last ? 16u | (2u + t.half) << 5 : 0)))
                    return -1;
                const unsigned off = g * t.width + col;
                if (gemm_at(d, a, t.b + off * row_bytes, t.c + off * 4, 1, width, group, packed_w4))
                    return -1;
                /* Fetch the next slab in the other half while the first TC group
                   runs. The TMA engine drains the previous store before reuse. */
                if (first && i + 1 < tiles &&
                    tma_prefetch(d, tma_geometry(i + 1, n, groups, group_limit, row_bytes),
                                 weights, stride, row_bytes))
                    return -1;
            }
        }
        if (transfer_2d(d, output + (t.group_first * n + t.col) * 4u, t.c,
                        t.width * 4u, t.groups, n * 4u,
                        Z15_TMA_STORE | Z15_TMA_WAIT | (2u + t.half) << 5))
            return -1;
    }
    return queue_add(d, CMDQ_ZERO, Z15_TMA_STATUS, Z15_TMA_BUSY | Z15_TMA_FAULT) || wr(d, Z15_NPU_BIND, 0);
}

enum { C19_SLAB_COLUMNS = 8 * PANEL, C19_SLAB_B = 0x2000, C19_SLAB_C = 0x90000 };

typedef struct { unsigned group, col, width, half; } dma_slab;

static dma_slab slab_at(unsigned i, unsigned n, unsigned per_group)
{
    const unsigned col = i % per_group * C19_SLAB_COLUMNS;
    const unsigned left = n - col;
    return (dma_slab){i / per_group, col, left < C19_SLAB_COLUMNS ? left : C19_SLAB_COLUMNS,
                      (i & 1u) * Z15_HALF_BYTES};
}

static int slab_load(c11b_z15 *d, dma_slab slab, unsigned weights, unsigned stride, unsigned row_bytes)
{
    return dma(d, weights + (slab.group * stride + slab.col) * row_bytes,
               slab.half + C19_SLAB_B, slab.width * row_bytes, 0);
}

static int slab_store(c11b_z15 *d, dma_slab slab, unsigned output, unsigned n)
{
    return dma(d, output + (slab.group * n + slab.col) * 4u,
               slab.half + C19_SLAB_C, slab.width * 4u, 1);
}

/* Keep the tensor panels and INT32 output layout unchanged. Only combine
   adjacent transfers from one K group within one scratch ownership half. */
static int schedule_coalesced(c11b_z15 *d, unsigned stage, unsigned weights, unsigned output,
                             unsigned n, unsigned k, unsigned group, unsigned packed_w4,
                             unsigned weight_stride)
{
    const unsigned row_bytes = packed_w4 ? group / 2 : group;
    const unsigned per_group = (n + C19_SLAB_COLUMNS - 1) / C19_SLAB_COLUMNS;
    const unsigned count = per_group * (k / group);
    if (NPU_A + k > C19_SLAB_B || C19_SLAB_B + C19_SLAB_COLUMNS * row_bytes > C19_SLAB_C ||
        C19_SLAB_C + C19_SLAB_COLUMNS * 4u > Z15_HALF_BYTES ||
        dma(d, stage, NPU_A, k, 0) ||
        (count > 1 && dma(d, stage, Z15_HALF_BYTES + NPU_A, k, 0)) ||
        slab_load(d, slab_at(0, n, per_group), weights, weight_stride, row_bytes))
        return -1;
    dma_slab prior = {0};
    for (unsigned i = 0; i < count; ++i) {
        const dma_slab slab = slab_at(i, n, per_group);
        for (unsigned part = 0; part < slab.width; part += PANEL) {
            const unsigned left = slab.width - part;
            const unsigned width = left < PANEL ? left : PANEL;
            if (gemm_at(d, slab.half + NPU_A + slab.group * group,
                        slab.half + C19_SLAB_B + part * row_bytes,
                        slab.half + C19_SLAB_C + part * 4u, 1, width, group, packed_w4))
                return -1;
            if (!part && i && slab_store(d, prior, output, n))
                return -1;
            if (left <= PANEL && i + 1 < count &&
                slab_load(d, slab_at(i + 1, n, per_group), weights, weight_stride, row_bytes))
                return -1;
            if (ready(d, Z15_NPU_DONE, Z15_NPU_BUSY))
                return -1;
        }
        prior = slab;
    }
    return slab_store(d, prior, output, n);
}

static int stage_activation(c11b_z15 *d, const int8_t *data, unsigned bytes)
{
    d->a8_local = d->g11b_a8_pending;
    d->g11b_a8_pending = 0;
    return d->a8_local ? 0 : host_write(d, d->ring, data, bytes);
}

static int schedule_grouped(c11b_z15 *d, unsigned stage, unsigned base_weight, unsigned base_result,
                            unsigned n, unsigned k, unsigned group, unsigned packed_w4,
                            unsigned weight_stride, unsigned rows, int resident_a)
{
    if (d->c19_coalesced && rows == 1 && n > PANEL)
        return schedule_coalesced(d, stage, base_weight, base_result, n, k, group, packed_w4, weight_stride);
    if (d->p19 && rows == 1 && n > TMA_PANEL)
        return schedule_tma(d, stage, base_weight, base_result, n, k, group, packed_w4, weight_stride);
    const unsigned row_bytes = packed_w4 ? group / 2 : group;
    const unsigned count = (k / group) * ((n + PANEL - 1) / PANEL);
    resident_a |= d->a8_local;
    if (resident_a && (k * rows > NPU_B - NPU_A ||
        (!d->a8_local && dma(d, stage, NPU_A, k * rows, 0)) ||
        (count > 1 && dma(d, stage, Z15_HALF_BYTES + NPU_A, k * rows, 0))))
        return -1;
    tile previous = tensor_tile(0, n);
    if (prepare_tile(d, stage, base_weight, previous, group, row_bytes, n, weight_stride, rows, resident_a) ||
        launch_tile(d, previous, rows, group, resident_a, packed_w4))
        return -1;
    for (unsigned ordinal = 1; ordinal < count; ++ordinal) {
        const tile next = tensor_tile(ordinal, n);
        if (d->pipeline) {
            if (prepare_tile(d, stage, base_weight, next, group, row_bytes, n, weight_stride, rows, resident_a) ||
                ready(d, Z15_NPU_DONE, Z15_NPU_BUSY) || launch_tile(d, next, rows, group, resident_a, packed_w4) ||
                store_tile(d, base_result, previous, rows))
                return -1;
        } else {
            if (ready(d, Z15_NPU_DONE, Z15_NPU_BUSY) || store_tile(d, base_result, previous, rows) ||
                prepare_tile(d, stage, base_weight, next, group, row_bytes, n, weight_stride, rows, resident_a) ||
                launch_tile(d, next, rows, group, resident_a, packed_w4))
                return -1;
        }
        previous = next;
    }
    if (ready(d, Z15_NPU_DONE, Z15_NPU_BUSY) || store_tile(d, base_result, previous, rows))
        return -1;
    return 0;
}

enum {
    REDUCE_PC = 0x2000, PACK_PC = 0x2400, PACK_BYTES = 65280,
    PACK_GRANULARITY = 96, PACK_LOCAL = 0x10000, PACK_META = 0x20000,
    PACK_META_RESERVE = 64
};

typedef struct {
    unsigned input, bytes, meta;
} packed_readback;

static int reduce_image(c11b_z15 *d);

static int launch_resident_gpu(c11b_z15 *d, unsigned pc, const uint32_t entries[4], unsigned local)
{
    if (ready(d, 0, Z15_GPU_BUSY))
        return -1;
    for (unsigned warp = 0; warp < 4; ++warp)
        if (queue_add(d, CMDQ_ZERO, Z15_GPU_SLOTS, Z15_GPU_PENDING | (1u << warp)) ||
            wr(d, Z15_GPU_PC, pc + entries[warp]) ||
            wr(d, Z15_GPU_JOB, (local >> 12) | warp << 24 | 16u << 16) ||
            action(d, Z15_START_GPU))
            return -1;
    return 0;
}

static int pack_prepare(c11b_z15 *d, unsigned input, unsigned bytes, packed_readback *out)
{
    const unsigned meta = d->queue_base - PACK_META_RESERVE;
    const unsigned remainder = bytes % PACK_BYTES / PACK_GRANULARITY * PACK_GRANULARITY;
    const uint32_t counts[16] = {PACK_BYTES / 12, [8] = remainder / 12};
    if (!bytes || ((input | bytes) & 31u) || input > meta || bytes > meta - input ||
        reduce_image(d) || host_write(d, meta, counts, sizeof(counts)))
        return -1;
    *out = (packed_readback){input, bytes, meta};
    return 0;
}

static unsigned pack_span(const packed_readback *p, unsigned pos)
{
    const unsigned available = p->bytes - pos;
    return available >= PACK_BYTES ? PACK_BYTES : available / PACK_GRANULARITY * PACK_GRANULARITY;
}

static int pack_schedule(c11b_z15 *d, const packed_readback *p)
{
    unsigned pos = 0;
    for (; p->bytes - pos >= PACK_GRANULARITY;) {
        const unsigned bytes = pack_span(p, pos);
        /* The compact prefix ends before the next unread source block,
           even when both regions share the same allocation. */
        if (dma(d, p->input + pos, 0, bytes, 0) ||
            dma(d, p->meta + (bytes == PACK_BYTES ? 0 : 32), PACK_META, 32, 0) ||
            launch_resident_gpu(d, PACK_PC, c18b_pack21_pc, 0) ||
            ready(d, Z15_GPU_DONE, Z15_GPU_BUSY) ||
            dma(d, p->input + pos / 3 * 2, PACK_LOCAL, bytes / 3 * 2, 1))
            return -1;
        pos += bytes;
    }
    const unsigned tail = p->bytes - pos;
    return tail && (dma(d, p->input + pos, 0, tail, 0) ||
                    dma(d, p->input + pos / 3 * 2, 0, tail, 1)) ? -1 : 0;
}

static int32_t signed21(uint32_t word)
{
    return (int32_t)((word & 0x1fffffu) ^ 0x100000u) - 0x100000;
}

static int packed_projection_read(c11b_z15 *d, const packed_readback *p,
                                  int32_t *output, enum valence_read_kind kind)
{
    const unsigned raw = p->bytes / PACK_GRANULARITY * PACK_GRANULARITY;
    const unsigned packed = raw / 3 * 2, tail = p->bytes - raw;
    if (host_read_as(d, p->input, output, packed + tail, kind))
        return -1;
    if (tail)
        memmove((uint8_t *)output + raw, (const uint8_t *)output + packed, tail);
    for (unsigned i = raw / 12; i-- > 0;) {
        const uint32_t lo = (uint32_t)output[i * 2], hi = (uint32_t)output[i * 2 + 1];
        output[i * 3] = signed21(lo);
        output[i * 3 + 1] = signed21(lo >> 21 | hi << 11);
        output[i * 3 + 2] = signed21(hi >> 10);
    }
    return 0;
}

static int pack_supported(const c11b_z15 *d, unsigned k, unsigned group, const int8_t *a8)
{
    if (!d->compact_readback || group != 64)
        return 0;
    /* Even a full signed INT8 weight lane keeps a G64 raw dot inside
       signed INT21 when activations never use -128. */
    for (unsigned i = 0; i < k; ++i)
        if (a8[i] == INT8_MIN)
            return 0;
    return 1;
}

int c11b_z15_project_grouped(void *ctx, const uint8_t *packed, unsigned n, unsigned k,
                           unsigned group, unsigned bits, const int8_t *a8, int32_t *result)
{
    c11b_z15 *d = ctx;
    if (!d || !packed || !a8 || !result || !n || n > MAX_OUTPUT || (n & 15u) || (k != QWEN_HIDDEN && k != QWEN_INTER) ||
        (size_t)n * k > MAX_EXPANDED || (group != 64 && group != 128) ||
        k % group || (bits != 4 && bits != 8))
        return -1;
    const unsigned stage = d->ring;
    unsigned base_weight = stage + EXPANDED;
    const unsigned base_result = stage + GEMM_OUTPUT;
    const void *weights = packed;
    const unsigned packed_w4 = d->target == VALENCE_P17 && bits == 4 ? P17_SIGNED_W4 : 0;
    const unsigned row_bytes = packed_w4 ? group / 2 : group;
    if (bits == 4 && !packed_w4) {
        widen(d->expanded, packed, (size_t)n * k / 2);
        weights = d->expanded;
        d->expanded_bytes += (size_t)n * k;
    }
    const size_t weight_bytes = (size_t)n * (k / group) * row_bytes;
    const uintptr_t image_base = (uintptr_t)d->resident_image;
    const uintptr_t address = (uintptr_t)packed;
    const uintptr_t offset = address - image_base;
    if (d->target == VALENCE_P17 && image_base && address >= image_base && !(offset & 31u) &&
        offset <= d->resident_bytes && weight_bytes <= d->resident_bytes - offset)
        base_weight = (unsigned)offset;
    else if (host_write(d, base_weight, weights, weight_bytes))
        return -1;
    if (stage_activation(d, a8, k))
        return -1;
    const int compact = k == QWEN_INTER && pack_supported(d, k, group, a8);
    const static_key key = {.kind = 1, .a8_local = (unsigned)d->a8_local, .k = k, .group = group, .n = n,
                            .weights = {base_weight}, .shape = {bits, (unsigned)compact}};
    const unsigned bytes = (k / group) * n * sizeof(*result);
    packed_readback packed_result;
    if (compact && pack_prepare(d, base_result, bytes, &packed_result))
        return -1;
    const int hit = cached_start(d, &key);
    if (hit < 0 || (!hit && (schedule_grouped(d, stage, base_weight, base_result, n, k, group, packed_w4, n, 1, 0) ||
                            (compact && pack_schedule(d, &packed_result)))))
        return -1;
    if (compact)
        return packed_projection_read(d, &packed_result, result, VALENCE_READ_DOWN);
    return host_read_as(d, base_result, result, bytes,
                        k == QWEN_INTER ? VALENCE_READ_DOWN : VALENCE_READ_O);
}

static int resident_offset(const c11b_z15 *d, const uint8_t *weights, size_t bytes, unsigned *offset)
{
    const uintptr_t base = (uintptr_t)d->resident_image, address = (uintptr_t)weights;
    const uintptr_t at = address - base;
    if (!base || address < base || (at & 31u) || at > d->resident_bytes ||
        bytes > d->resident_bytes - at)
        return -1;
    *offset = (unsigned)at;
    return 0;
}

static int project_parallel(void *ctx, const valence_raw_projection *jobs, unsigned count,
                            unsigned group, const int8_t *input)
{
    c11b_z15 *d = ctx;
    const unsigned stage = d->ring;
    unsigned weights[3], offsets[3];
    unsigned next = stage + GEMM_OUTPUT;
    if (!count || count > 3 || (group != 64 && group != 128))
        return -1;
    for (unsigned i = 0; i < count; ++i) {
        const unsigned n = jobs[i].rows, bits = jobs[i].bits;
        if (!n || n > MAX_OUTPUT || n % 16 || (bits != 4 && bits != 8) ||
            resident_offset(d, jobs[i].packed, (size_t)n * QWEN_HIDDEN * bits / 8, weights + i))
            return -1;
        offsets[i] = next;
        next += n * (QWEN_HIDDEN / group) * 4;
    }
    if (next > stage + STAGE_DDR || stage_activation(d, input, QWEN_HIDDEN))
        return -1;
    static_key key = {.kind = 2, .a8_local = (unsigned)d->a8_local, .group = group, .n = count};
    for (unsigned i = 0; i < count; ++i) {
        key.weights[i] = weights[i];
        key.shape[i] = jobs[i].rows * 16u + jobs[i].bits;
    }
    const int hit = cached_start(d, &key);
    if (hit < 0)
        return -1;
    for (unsigned i = 0; !hit && i < count; ++i)
        if (schedule_grouped(d, stage, weights[i], offsets[i], jobs[i].rows,
                             QWEN_HIDDEN, group, jobs[i].bits == 4, jobs[i].rows, 1, 0))
            return -1;
    for (unsigned i = 0; i < count; ++i)
        if (host_read_as(d, offsets[i], jobs[i].partials, jobs[i].rows * (QWEN_HIDDEN / group) * 4u,
                         count == 3 ? VALENCE_READ_QKV : VALENCE_READ_GATE_UP))
            return -1;
    return 0;
}

static int project_head(void *ctx, const uint8_t *weights, unsigned first, unsigned rows, unsigned vocab,
                        unsigned group, unsigned bits, const int8_t *input, int32_t *partials)
{
    c11b_z15 *d = ctx;
    unsigned offset;
    const unsigned stage = d->ring;
    /* The full Q16-epilogue input is 8,508,416 bytes at G=64.
       It may occupy the ring up to the independently placed CMDQ buffer. */
    const unsigned output = stage + (d->c17_head ? 4096u : GEMM_OUTPUT);
    const unsigned limit = d->c17_head ? d->queue_base : stage + STAGE_DDR;
    const unsigned panel = d->c17_head ? QWEN_VOCAB : C16_HEAD_PANEL;
    if (group != 64 && group != 128)
        return -1;
    const unsigned groups = QWEN_HIDDEN / group;
    const unsigned bytes = rows * groups * 4;
    if (!rows || rows > panel || ((rows | first) & 15u) || first > vocab || rows > vocab - first ||
        (bits != 4 && bits != 8) || (output > limit || bytes > limit - output) ||
        resident_offset(d, weights, (size_t)vocab * QWEN_HIDDEN * bits / 8, &offset))
        return -1;
    offset += first * (group * bits / 8);
    if (stage_activation(d, input, QWEN_HIDDEN))
        return -1;
    const int compact = pack_supported(d, QWEN_HIDDEN, group, input);
    const static_key key = {.kind = 3, .a8_local = (unsigned)d->a8_local, .k = vocab, .group = group, .n = rows,
                            .weights = {offset}, .shape = {bits, first, (unsigned)compact}};
    packed_readback packed_result;
    if (compact && pack_prepare(d, output, bytes, &packed_result))
        return -1;
    const int hit = cached_start(d, &key);
    if (hit < 0 || (!hit && (schedule_grouped(d, stage, offset, output, rows, QWEN_HIDDEN,
                                             group, bits == 4, vocab, 1, d->c17_head) ||
                            (compact && pack_schedule(d, &packed_result)))))
        return -1;
    return compact ? packed_projection_read(d, &packed_result, partials, VALENCE_READ_HEAD) :
                     host_read_as(d, output, partials, bytes, VALENCE_READ_HEAD);
}

static int project_rows(void *ctx, const uint8_t *weights, unsigned n, unsigned k,
                        unsigned group, unsigned bits, unsigned rows,
                        const int8_t *activation, int32_t *partials)
{
    c11b_z15 *d = ctx;
    enum { OUTPUT_OFFSET = 128 * 1024 };
    unsigned offset;
    if (!rows || rows > C16_PREFILL_ROWS || !n || n > MAX_OUTPUT || n % 16 ||
        (k != QWEN_HIDDEN && k != QWEN_INTER) || (group != 64 && group != 128) ||
        k % group || (bits != 4 && bits != 8) ||
        resident_offset(d, weights, (size_t)n * k * bits / 8, &offset))
        return -1;
    const unsigned out_bytes = (k / group) * n * rows * 4u;
    const unsigned stage = d->ring;
    const unsigned output = stage + OUTPUT_OFFSET;
    d->a8_local = 0;
    if (k * rows > OUTPUT_OFFSET || out_bytes > STAGE_DDR - OUTPUT_OFFSET ||
        host_write(d, stage, activation, k * rows) ||
        schedule_grouped(d, stage, offset, output, n, k, group, bits == 4, n, rows, 0))
        return -1;
    return host_read(d, output, partials, out_bytes);
}

/* Raw products are independent across batch rows. The host applies each
   token's own dynamic Q0.8 coefficient with the same rounding as C15. */
/* The weight image remains in its original public format on the host.
   The device copy is reordered once from [OC/16][K group] to [K group][OC]. */
static int repack_w4(c11b_z15 *d, const uint8_t *packed, unsigned n, unsigned group, unsigned *offset)
{
    const unsigned chunk = 16 * (group / 2), groups = QWEN_HIDDEN / group;
    const unsigned bytes = n * QWEN_HIDDEN / 2;
    if (resident_offset(d, packed, bytes, offset))
        return -1;
    for (unsigned i = 0; i < d->repack_count; ++i)
        if (d->repacked[i] == *offset)
            return 0;
    if (d->repack_count == C18_REPACK_SLOTS)
        return -1;
    if (!d->repack_buffer)
        d->repack_buffer = malloc(QWEN_HIDDEN * QWEN_INTER / 2);
    if (!d->repack_buffer)
        return -1;
    const unsigned panels = n / 16;
    for (unsigned g = 0; g < groups; ++g)
        for (unsigned p = 0; p < panels; ++p)
            memcpy(d->repack_buffer + (g * panels + p) * chunk,
                   packed + (p * groups + g) * chunk, chunk);
    if (host_write(d, *offset, d->repack_buffer, bytes))
        return -1;
    d->repacked[d->repack_count++] = *offset;
    if (d->repack_count == C18_REPACK_SLOTS) {
        free(d->repack_buffer);
        d->repack_buffer = NULL;
    }
    return 0;
}

static int project_block16_wide(void *ctx, const valence_block16_projection *jobs, unsigned count,
                                unsigned group, unsigned rows, const int8_t *a8)
{
    c11b_z15 *d = ctx;
    enum { OUTPUT_OFFSET = 128 * 1024 };
    if (!count || count > 2 || !rows || rows > C16_PREFILL_ROWS || (group != 64 && group != 128))
        return -1;
    const unsigned stage = d->ring;
    unsigned output = stage + OUTPUT_OFFSET, lengths[2], offsets[2];
    static_key key = {.kind = 4, .group = group, .n = count};
    for (unsigned i = 0; i < count; ++i) {
        const unsigned n = jobs[i].channels;
        if (!n || n > MAX_OUTPUT || n % 16 ||
            repack_w4(d, jobs[i].packed, n, group, key.weights + i * 2) ||
            (jobs[i].fine && repack_w4(d, jobs[i].fine, n, group, key.weights + i * 2 + 1)))
            return -1;
        key.shape[i] = n;
        lengths[i] = n * (QWEN_HIDDEN / group) * 4u * rows;
        offsets[i] = output;
        output += lengths[i] * (jobs[i].fine ? 2u : 1u);
    }
    if (output > d->queue_base || stage_activation(d, a8, QWEN_HIDDEN * rows))
        return -1;
    key.a8_local = (unsigned)d->a8_local;
    const int hit = rows == 1 ? cached_start(d, &key) : 0;
    if (hit < 0)
        return -1;
    for (unsigned i = 0; !hit && i < count; ++i)
        for (unsigned j = 0; j < (jobs[i].fine ? 2u : 1u); ++j)
            if (schedule_grouped(d, stage, key.weights[i * 2 + j], offsets[i] + j * lengths[i],
                                 jobs[i].channels, QWEN_HIDDEN, group, 1, jobs[i].channels, rows,
                                 rows == 1))
                return -1;
    for (unsigned i = 0; i < count; ++i)
        if (host_read_as(d, offsets[i], jobs[i].partials, lengths[i] * (jobs[i].fine ? 2u : 1u),
                         jobs[i].channels == QWEN_HIDDEN ? VALENCE_READ_O : VALENCE_READ_GATE_UP))
            return -1;
    return 0;
}

enum {
    REDUCE_RAW = 0x80000, REDUCE_COEFF = REDUCE_RAW + 0x10000,
    REDUCE_DDR_META = 32 * 1024, REDUCE_DDR_OUT = 128 * 1024,
    REDUCE_MAX_TILES = 2 * ((MAX_OUTPUT + PANEL - 1) / PANEL)
};

typedef struct {
    unsigned width, stride, col, half, chunks, meta, meta_bytes, output, weights[2];
} reduce_tile;

static int reduce_image(c11b_z15 *d)
{
    if (d->reduce_resident)
        return 0;
    if (ready(d, 0, Z15_GPU_BUSY) || queue_flush(d))
        return -1;
    for (unsigned i = 0; i < sizeof(c18b_reduce_words) / sizeof(*c18b_reduce_words); ++i)
        if (wr(d, Z15_PROGRAM + REDUCE_PC + i * 4u, c18b_reduce_words[i]))
            return -1;
    if (d->compact_readback)
        for (unsigned i = 0; i < sizeof(c18b_pack21_words) / sizeof(*c18b_pack21_words); ++i)
            if (wr(d, Z15_PROGRAM + PACK_PC + i * 4u, c18b_pack21_words[i]))
                return -1;
    d->reduce_resident = 1;
    return 0;
}

static int reduce_load(c11b_z15 *d, const reduce_tile *t, unsigned group, unsigned chunk)
{
    const unsigned groups = QWEN_HIDDEN / group, pass = chunk / groups;
    const unsigned span = t->width * group / 2;
    const unsigned offset = (chunk % groups * t->stride + t->col) * group / 2;
    return dma(d, t->weights[pass] + offset, t->half + NPU_B + chunk * span, span, 0);
}

static int reduce_gemm(c11b_z15 *d, const reduce_tile *t, unsigned group, unsigned chunk)
{
    const unsigned g = chunk % (QWEN_HIDDEN / group);
    return gemm_at(d, t->half + NPU_A + g * group,
                   t->half + NPU_B + chunk * t->width * group / 2,
                   t->half + REDUCE_RAW + chunk * t->width * 4,
                   1, t->width, group, P17_SIGNED_W4);
}

static int reduce_store(c11b_z15 *d, const reduce_tile *t)
{
    return ready(d, Z15_GPU_DONE, Z15_GPU_BUSY) ||
           dma(d, t->output, t->half + REDUCE_RAW, t->width * 4, 1);
}

static int schedule_reduce(c11b_z15 *d, const reduce_tile *tiles, unsigned count, unsigned group)
{
    const reduce_tile *prior = NULL;
    for (unsigned i = 0; i < count; ++i) {
        const reduce_tile *t = tiles + i;
        if ((!i || i == 1) && dma(d, d->ring, t->half + NPU_A, QWEN_HIDDEN, 0))
            return -1;
        for (unsigned j = 0; j < t->chunks; ++j)
            if (reduce_load(d, t, group, j))
                return -1;
        if (dma(d, t->meta, t->half + REDUCE_COEFF, t->meta_bytes, 0))
            return -1;
        for (unsigned j = 0; j < t->chunks; ++j)
            if (reduce_gemm(d, t, group, j) ||
                (!j && prior && reduce_store(d, prior)) ||
                ready(d, Z15_NPU_DONE, Z15_NPU_BUSY))
                return -1;
        if (launch_resident_gpu(d, REDUCE_PC, c18b_reduce_pc, t->half + REDUCE_RAW))
            return -1;
        prior = t;
    }
    return reduce_store(d, prior);
}

static int project_block16_reduce(void *ctx, const valence_block16_projection *jobs, unsigned count,
                                  unsigned group, const int8_t *a8)
{
    c11b_z15 *d = ctx;
    if (!count || count > 2 || (group != 64 && group != 128))
        return -1;
    const unsigned groups = QWEN_HIDDEN / group;
    uint32_t meta[(REDUCE_DDR_OUT - REDUCE_DDR_META) / sizeof(uint32_t)];
    reduce_tile tiles[REDUCE_MAX_TILES];
    unsigned used = 0, count_tiles = 0, offset[2];
    unsigned output = d->ring + REDUCE_DDR_OUT;
    static_key key = {.kind = 5, .group = group, .n = count};
    for (unsigned i = 0; i < count; ++i) {
        const unsigned n = jobs[i].channels, passes = jobs[i].fine ? 2 : 1;
        if (!n || n > MAX_OUTPUT || n % 16 || !jobs[i].coefficients ||
            repack_w4(d, jobs[i].packed, n, group, key.weights + 2 * i) ||
            (jobs[i].fine && repack_w4(d, jobs[i].fine, n, group, key.weights + 2 * i + 1)))
            return -1;
        key.shape[i] = n;
        offset[i] = output;
        for (unsigned first = 0; first < n; first += PANEL) {
            const unsigned width = n - first < PANEL ? n - first : PANEL;
            const unsigned columns = width / 16, chunks = groups * passes;
            const unsigned words = (8u + columns * chunks + 7u) & ~7u;
            if (words > sizeof(meta) / sizeof(*meta) - used || count_tiles == REDUCE_MAX_TILES ||
                NPU_B + width * chunks * group / 2 > REDUCE_RAW || width * chunks * 4 > 0x10000)
                return -1;
            tiles[count_tiles] = (reduce_tile){
                .width = width, .stride = n, .col = first, .half = count_tiles % 2 * Z15_HALF_BYTES,
                .chunks = chunks, .meta = d->ring + REDUCE_DDR_META + used * 4,
                .meta_bytes = words * 4, .output = output + first * 4,
                .weights = {key.weights[2 * i], key.weights[2 * i + 1]}
            };
            ++count_tiles;
            uint32_t *data = meta + used;
            memset(data, 0, words * sizeof(*data));
            data[0] = width;
            data[1] = chunks;
            for (unsigned g = 0; g < groups; ++g)
                for (unsigned pass = 0; pass < passes; ++pass)
                    for (unsigned p = 0; p < columns; ++p)
                        data[8 + (pass * groups + g) * columns + p] =
                            jobs[i].coefficients[((first / 16 + p) * groups + g) * passes + pass];
            used += words;
        }
        output += n * 4;
    }
    if (output > d->queue_base || reduce_image(d) ||
        host_write(d, d->ring, a8, QWEN_HIDDEN) ||
        host_write(d, d->ring + REDUCE_DDR_META, meta, used * sizeof(*meta)))
        return -1;
    const int hit = cached_start(d, &key);
    if (hit < 0 || (!hit && schedule_reduce(d, tiles, count_tiles, group)))
        return -1;
    for (unsigned i = 0; i < count; ++i)
        if (host_read_as(d, offset[i], jobs[i].partials, jobs[i].channels * 4u,
                         jobs[i].channels == QWEN_HIDDEN ? VALENCE_READ_O : VALENCE_READ_GATE_UP))
            return -1;
    return 0;
}

static int project_block16_rows(void *ctx, const uint8_t *packed, const uint8_t *fine,
                                unsigned n, unsigned group, unsigned rows,
                                const int8_t *activation, int32_t *partials)
{
    c11b_z15 *d = ctx;
    enum { WIDTH = 16, B_BASE = 0x5000, C_BASE = 0xf6000, OUTPUT_OFFSET = 128 * 1024 };
    if (!rows || rows > C16_PREFILL_ROWS || !n || n > MAX_OUTPUT || n % WIDTH ||
        (group != 64 && group != 128))
        return -1;
    const unsigned stage = d->ring, output = stage + OUTPUT_OFFSET;
    const unsigned passes = fine ? 2 : 1, chunks = (QWEN_HIDDEN / group) * passes;
    const unsigned panel_bytes = WIDTH * QWEN_HIDDEN / 2;
    const unsigned max_panels = (C_BASE - B_BASE) / (panel_bytes * passes);
    const unsigned chunk_result = rows * WIDTH * 4u, panel_result = chunks * chunk_result;
    const unsigned count = n / WIDTH, bytes = count * panel_result;
    unsigned weights[2];
    if (NPU_A + QWEN_HIDDEN * rows > B_BASE || C_BASE + panel_result > Z15_HALF_BYTES ||
        bytes > RESIDUAL_RING - OUTPUT_OFFSET ||
        resident_offset(d, packed, n * QWEN_HIDDEN / 2, weights) ||
        (fine && resident_offset(d, fine, n * QWEN_HIDDEN / 2, weights + 1)) ||
        host_write(d, stage, activation, QWEN_HIDDEN * rows))
        return -1;
    for (unsigned first = 0, half = 0; first < count; first += max_panels, half ^= Z15_HALF_BYTES) {
        const unsigned panels = count - first < max_panels ? count - first : max_panels;
        if (dma(d, stage, half + NPU_A, QWEN_HIDDEN * rows, 0))
            return -1;
        for (unsigned pass = 0; pass < passes; ++pass)
            if (dma(d, weights[pass] + first * panel_bytes,
                    half + B_BASE + pass * panels * panel_bytes, panels * panel_bytes, 0))
                return -1;
        for (unsigned p = 0; p < panels; ++p) {
            for (unsigned chunk = 0; chunk < chunks; ++chunk) {
                const unsigned g = chunk / passes, pass = chunk % passes;
                const unsigned a = half + NPU_A + g * group * rows;
                const unsigned b = half + B_BASE + (pass * panels + p) * panel_bytes + g * WIDTH * (group / 2);
                const unsigned c = half + C_BASE + chunk * chunk_result;
                if (gemm_at(d, a, b, c, rows, WIDTH, group, P17_SIGNED_W4) ||
                    ready(d, Z15_NPU_DONE, Z15_NPU_BUSY))
                    return -1;
            }
            if (dma(d, output + (first + p) * panel_result, half + C_BASE, panel_result, 1))
                return -1;
        }
    }
    return host_read(d, output, partials, bytes);
}

/* One activation and one contiguous W4 window per scratch half. Only the
   completed INT32 projection travels back to the host. */
static int schedule_block16(c11b_z15 *d, const uint8_t *packed, const uint8_t *fine,
                            unsigned n, unsigned k,
                           unsigned group, const uint16_t *coeff, unsigned output, int staged)
{
    enum { WIDTH = 16, C_BASE = 0xf8000, CONTINUE = 1u << 18, DEFER = 1u << 19,
           GROUP_SCALE = 4u };
    if (!d || !packed || !coeff || d->target != VALENCE_P17 || !n || n > MAX_OUTPUT || n % WIDTH ||
        k != QWEN_HIDDEN || (group != 64 && group != 128) || k % group)
        return -1;
    const unsigned group_count = k / group;
    const unsigned panel_bytes = WIDTH * k / 2;
    const unsigned passes = fine ? 2 : 1;
    const unsigned max_panels = (C_BASE - NPU_B) / (panel_bytes * passes);
    const unsigned count = n / WIDTH;
    const unsigned stage = d->ring;
    const uintptr_t image = (uintptr_t)d->resident_image;
    const size_t bytes = (size_t)n * k / 2;
    unsigned weights[2];
    for (unsigned pass = 0; pass < passes; ++pass) {
        const uint8_t *base = pass ? fine : packed;
        const uintptr_t address = (uintptr_t)base, offset = address - image;
        weights[pass] = stage + EXPANDED + pass * (unsigned)bytes;
        if (image && address >= image && !(offset & 31u) &&
            offset <= d->resident_bytes && bytes <= d->resident_bytes - offset)
            weights[pass] = (unsigned)offset;
        else if (staged || host_write(d, weights[pass], base, bytes))
            return -1;
    }

    unsigned half = 0;
    for (unsigned first = 0; first < count; first += max_panels, half ^= Z15_HALF_BYTES) {
        unsigned panels = count - first < max_panels ? count - first : max_panels;
        if (dma(d, stage, half + NPU_A, k, 0))
            return -1;
        for (unsigned pass = 0; pass < passes; ++pass)
            if (dma(d, weights[pass] + first * panel_bytes,
                    half + NPU_B + pass * panels * panel_bytes, panels * panel_bytes, 0))
                return -1;
        const unsigned chunks = group_count * passes;
        for (unsigned p = 0; p < panels; ++p)
            for (unsigned chunk = 0; chunk < chunks; ++chunk) {
                const unsigned g = chunk / passes, pass = chunk % passes;
                const unsigned coefficient = coeff[(first + p) * chunks + chunk];
                if (coefficient > 256)
                    return -1;
                const unsigned flags = (chunk ? CONTINUE : 0) | (chunk + 1 < chunks ? DEFER : 0);
                const word words[] = {
                    {Z15_NPU_DIMS, 1 | WIDTH << 16}, {Z15_NPU_K, group | group << 16},
                    {Z15_NPU_A, half + NPU_A + g * group},
                    {Z15_NPU_B, half + NPU_B + (pass * panels + p) * panel_bytes + g * WIDTH * (group / 2)},
                    {Z15_NPU_C, half + C_BASE + p * WIDTH * 4}, {Z15_NPU_BIAS, 0},
                    {Z15_NPU_FLAGS, flags}, {Z15_NPU_SHAPE, 0}, {Z15_NPU_SLICE, 0}, {Z15_NPU_PARTIAL, 0},
                    {P17_WEIGHT_CONFIG, P17_SIGNED_W4 | GROUP_SCALE | coefficient << 7}
                };
                const valence_cmd_batch_t batch = {words, sizeof(words) / sizeof(words[0]), Z15_START_NPU};
                if (ready(d, 0, Z15_NPU_BUSY) || submit_batch(d, &batch) ||
                    ready(d, Z15_NPU_DONE, Z15_NPU_BUSY))
                    return -1;
            }
        if (dma(d, output + first * WIDTH * 4, half + C_BASE, panels * WIDTH * 4, 1))
            return -1;
    }
    return 0;
}

int c11b_z15_project_block16(void *ctx, const uint8_t *packed, const uint8_t *fine,
                            unsigned n, unsigned k, unsigned group, const int8_t *a8,
                            const uint16_t *coeff, int32_t *out)
{
    c11b_z15 *d = ctx;
    if (!d || !a8 || !out || k != QWEN_HIDDEN || d->target != VALENCE_P17)
        return -1;
    const unsigned output = d->ring + GEMM_OUTPUT;
    return host_write(d, d->ring, a8, k) ||
           schedule_block16(d, packed, fine, n, k, group, coeff, output, 0) ||
           host_read_as(d, output, out, n * sizeof(*out),
                        n == QWEN_HIDDEN ? VALENCE_READ_O : VALENCE_READ_GATE_UP) ? -1 : 0;
}

static int project_block16_pair(void *ctx, const valence_block16_projection *jobs,
                                unsigned group, const int8_t *a8)
{
    c11b_z15 *d = ctx;
    const unsigned base = d->ring + GEMM_OUTPUT;
    unsigned output = base;
    if (host_write(d, d->ring, a8, QWEN_HIDDEN))
        return -1;
    for (unsigned i = 0; i < 2; ++i) {
        const valence_block16_projection *job = jobs + i;
        if (schedule_block16(d, job->packed, job->fine, job->channels, QWEN_HIDDEN,
                             group, job->coefficients, output, 1))
            return -1;
        output += job->channels * 4u;
    }
    output = base;
    for (unsigned i = 0; i < 2; ++i) {
        const unsigned bytes = jobs[i].channels * 4u;
        if (host_read_as(d, output, jobs[i].partials, bytes, VALENCE_READ_GATE_UP))
            return -1;
        output += bytes;
    }
    return 0;
}

static int project(void *ctx, const uint8_t *packed, unsigned n, unsigned k,
                   const int8_t *a8, int32_t *result)
{
    return c11b_z15_project_grouped(ctx, packed, n, k, QWEN_GROUP, 4, a8, result);
}

static int ew(c11b_z15 *d, unsigned a, unsigned b, unsigned c, unsigned length,
              unsigned h, unsigned channels, unsigned op, unsigned scale, unsigned shift,
              unsigned eps)
{
    const word desc[] = {
        {Z15_EW_A, a}, {Z15_EW_B, b}, {Z15_EW_C, c}, {Z15_EW_D, 0},
        {Z15_EW_LENGTH, length}, {Z15_EW_SHAPE, h}, {Z15_EW_CHANNELS, channels},
        {Z15_EW_FLAGS, op | scale << 8 | shift << 24}, {Z15_EW_EPS, eps}
    };
    uint64_t first, last;
    if (ready(d, 0, Z15_NPU_BUSY) || config(d, desc, sizeof(desc) / sizeof(desc[0])) ||
        ticks(d, Z15_NPU_CYCLES, &first) || action(d, Z15_START_EW) ||
        ready(d, Z15_NPU_DONE, Z15_NPU_BUSY) || ticks(d, Z15_NPU_CYCLES, &last) || last < first)
        return -1;
    d->vpu_ticks += last - first;
    return 0;
}

static int rms_hw(void *ctx, const int8_t *a, const int8_t *g, unsigned gain,
                   unsigned eps, unsigned shift, int8_t *result)
{
    c11b_z15 *d = ctx;
    const unsigned buf = d->ring + STAGE_DDR;
    return upload(d, A, buf, a, QWEN_HIDDEN) ||
           upload(d, B, buf + 8192, g, QWEN_HIDDEN) ||
           ew(d, A, B, C, QWEN_HIDDEN, 1, QWEN_HIDDEN, 7, gain, shift, eps) ||
           download(d, C, buf + VECTOR_OUTPUT, result, QWEN_HIDDEN);
}

static int swiglu_hw(void *ctx, const int8_t *gate, const int8_t *up, const int8_t *lut,
                      unsigned shift, int8_t *result)
{
    c11b_z15 *d = ctx;
    const unsigned buf = d->ring + STAGE_DDR;
    if (upload(d, A, buf, gate, QWEN_INTER) ||
        upload(d, B, buf + 8192, up, QWEN_INTER) || ready(d, 0, Z15_NPU_BUSY))
        return -1;
    if (d->turbo || d->cmdq) {
        for (unsigned i = 0; i < 256; i += 4) {
            uint32_t packed = (uint8_t)lut[i] | (uint32_t)(uint8_t)lut[i + 1] << 8 |
                              (uint32_t)(uint8_t)lut[i + 2] << 16 |
                              (uint32_t)(uint8_t)lut[i + 3] << 24;
            if (wr(d, V3_ACTIVATION_PACKED + i, packed))
                return -1;
        }
        if (error_reg(d))
            return -1;
    } else {
        for (unsigned i = 0; i < 256; ++i)
            if (wr(d, Z15_ACTIVATION, i | (unsigned)(uint8_t)lut[i] << 8) ||
                action(d, Z15_WRITE_ACT))
                return -1;
    }
    return ew(d, A, 0, MID, QWEN_INTER, 0, 0, 11, 1, 0, 0) ||
           ew(d, MID, B, C, QWEN_INTER, 0, 0, 6, 1, shift, 0) ||
           download(d, C, buf + VECTOR_OUTPUT, result, QWEN_INTER);
}

static int launch_warps(c11b_z15 *d, unsigned offset, const uint32_t *code, size_t length,
                        const uint32_t pc[4], int *resident)
{
    if (ready(d, 0, Z15_GPU_BUSY))
        return -1;
    if (!*resident) {
        for (size_t i = 0; i < length; ++i)
            if (wr(d, Z15_PROGRAM + offset + (unsigned)i * 4, code[i]))
                return -1;
        *resident = 1;
    }
    for (unsigned warp = 0; warp < 4; ++warp) {
        const uint32_t wait = Z15_GPU_PENDING | (1u << warp);
        if (d->cmdq) {
            if (queue_add(d, CMDQ_ZERO, Z15_GPU_SLOTS, wait))
                return -1;
        } else {
            unsigned i = 0;
            uint32_t slots;
            do {
                if (rd(d, Z15_GPU_SLOTS, &slots) || (slots & Z15_GPU_SLOT_FAULTS) || ++i == POLL)
                    return -1;
            } while (slots & wait);
        }
        if (wr(d, Z15_GPU_PC, offset + pc[warp]) ||
            wr(d, Z15_GPU_JOB, warp << 24 | 16u << 16) ||
            action(d, Z15_START_GPU))
            return -1;
    }
    return ready(d, Z15_GPU_DONE, Z15_GPU_BUSY);
}

static int rope_hw(void *ctx, int32_t *q, int32_t *k, const uint8_t *trig)
{
    c11b_z15 *d = ctx;
    const unsigned buf = d->ring + STAGE_DDR;
    const size_t q_bytes = 7 * QWEN_HEAD_DIM * sizeof(*q);
    const size_t k_bytes = QWEN_HEAD_DIM * sizeof(*k);
    int32_t staged[8 * QWEN_HEAD_DIM];
    if (upload(d, 0x900, buf + 8192, trig, C11B_TRIG_BYTES))
        return -1;
    for (unsigned group = 0; group < 2; ++group) {
        int32_t *qi = q + group * 7 * QWEN_HEAD_DIM;
        int32_t *ki = k + group * QWEN_HEAD_DIM;
        memcpy(staged, qi, q_bytes);
        memcpy(staged + 7 * QWEN_HEAD_DIM, ki, k_bytes);
        if (upload(d, A, buf, staged, sizeof(staged)) ||
            launch_warps(d, 0, c11b_rope_words, sizeof(c11b_rope_words) / sizeof(uint32_t),
                         c11b_rope_pc, &d->rope_resident) ||
            download(d, A, buf + VECTOR_OUTPUT, staged, sizeof(staged)))
            return -1;
        memcpy(qi, staged, q_bytes);
        memcpy(ki, staged + 7 * QWEN_HEAD_DIM, k_bytes);
    }
    return 0;
}

static int attention_one(c11b_z15 *d, unsigned half, unsigned key, unsigned q,
                         unsigned out, unsigned pos, unsigned shift)
{
    const word words[] = {
        {Z15_NPU_DIMS, C11B_PITCH | QWEN_HEAD_DIM << 16},
        {Z15_NPU_K, QWEN_HEAD_DIM | C11B_PITCH << 16},
        {Z15_NPU_A, half + q}, {Z15_NPU_B, half + key}, {Z15_NPU_C, half + out},
        {Z15_ATTN_CONTROL, 4u | 2u | 1u << 8 | shift << 20},
        {Z15_ATTN_V, half + key + HEAD_CACHE}, {Z15_ATTN_SCORES, half + AS},
        {Z15_ATTN_P, half + AP}, {Z15_ATTN_POSITION, pos}
    };
    return ready(d, 0, Z15_NPU_BUSY) || config(d, words, sizeof(words) / sizeof(words[0])) ||
           action(d, Z15_START_ATTN) || ready(d, Z15_NPU_DONE, Z15_NPU_BUSY);
}

static int cache_view(c11b_z15 *d, unsigned half, unsigned key, unsigned group,
                      int8_t *keys, int8_t *values)
{
    int8_t page[HEAD_CACHE];
    const unsigned buf = d->ring + CACHE_DDR;
    if (download(d, half + key, buf, page, HEAD_CACHE))
        return -1;
    for (unsigned i = 0; i < C11B_PITCH; ++i)
        memcpy(keys + i * C11B_KV_WIDTH + group * QWEN_HEAD_DIM,
               page + i * QWEN_HEAD_DIM, QWEN_HEAD_DIM);
    if (download(d, half + key + HEAD_CACHE, buf, page, HEAD_CACHE))
        return -1;
    for (unsigned i = 0; i < C11B_PITCH; ++i)
        for (unsigned c = 0; c < QWEN_HEAD_DIM; ++c)
            values[i * C11B_KV_WIDTH + group * QWEN_HEAD_DIM + c] = page[c * C11B_PITCH + i];
    return 0;
}

static int attention_hw(void *ctx, unsigned layer, unsigned pos, const int8_t *q, const int8_t *k,
                        const int8_t *v, const unsigned *shift, int8_t *out,
                        int8_t *snapshot_k, int8_t *snapshot_v)
{
    c11b_z15 *d = ctx;
    const unsigned buf = d->ring + STAGE_DDR;
    const unsigned key = KEY + layer * 2 * HEAD_CACHE;
    static const uint8_t zero[2 * HEAD_CACHE] = {0};
    for (unsigned group = 0; group < QWEN_KV_HEADS; ++group) {
        const unsigned half = group * Z15_HALF_BYTES, width = 7 * QWEN_HEAD_DIM;
        if ((!pos && upload(d, half + key, buf + 32768, zero, sizeof(zero))) ||
            upload(d, half + AQ, buf, q + group * width, width) ||
            upload(d, half + key + pos * QWEN_HEAD_DIM, buf + 8192, k + group * QWEN_HEAD_DIM, QWEN_HEAD_DIM) ||
            upload(d, half + AV, buf + 16384, v + group * QWEN_HEAD_DIM, QWEN_HEAD_DIM) ||
            ew(d, half + AV, 0, half + key + HEAD_CACHE + pos, 1 + 63 * C11B_PITCH,
               1, QWEN_HEAD_DIM | C11B_PITCH << 16, 9, 1, 0, 0))
            return -1;
        for (unsigned h = 0; h < 7; ++h) {
            unsigned col = h * QWEN_HEAD_DIM;
            if (attention_one(d, half, key, AQ + col, AO + col, pos, shift[group * 7 + h]))
                return -1;
        }
        if (download(d, half + AO, buf + VECTOR_OUTPUT, out + group * width, width) ||
            (snapshot_k && snapshot_v && cache_view(d, half, key, group, snapshot_k, snapshot_v)))
            return -1;
    }
    return 0;
}

static c11b_z15 *open_device(const ysyx_hal_t *hal, const uint8_t *image, size_t count,
                            valence_target target, const char **error, int probe)
{
    const unsigned ring_bytes = target == VALENCE_P17 && image && count >= 8 &&
        (!memcmp(image, "YSQC14D", 8) || !memcmp(image, "YSQC14H", 8)) ? RESIDUAL_RING : RING;
    if ((target != VALENCE_STEP2 && target != VALENCE_P17) || !image || !count ||
        count > Z15_POOL_SIZE - ring_bytes - 32 || !hal || !hal->mmio_read32 ||
        !hal->mmio_write32 || !hal->ddr_write || !hal->ddr_read || !hal->cache_sync)
        return NULL;
    c11b_z15 *d = calloc(1, sizeof(*d));
    if (!d)
        return NULL;
    d->profile_enabled = c18c_profile_enabled();
    d->target = target;
    if (target == VALENCE_STEP2)
        d->expanded = malloc(MAX_EXPANDED);
    d->hal = hal;
    d->pipeline = 1;
    d->ring = ((unsigned)count + 31u) & ~31u;
    d->ops = (c11b_ops){d, project, rms_hw, rope_hw, attention_hw, swiglu_hw, bad};
    uint32_t magic, version;
    if ((target == VALENCE_STEP2 && !d->expanded) ||
        rd(d, Z15_MAGIC, &magic) || magic != Z15_MAGIC_VALUE ||
        rd(d, Z15_VERSION, &version) || (version & Z15_VERSION_COMPAT_MASK) != Z15_VERSION_VALUE ||
        ready(d, 0, Z15_GPU_BUSY | Z15_DMA_BUSY | Z15_NPU_BUSY)) {
        if (error)
            *error = "Qwen allocation, Z15 ABI, or DDR initialization failed";
        c11b_z15_close(d);
        return NULL;
    }
    const int mode = probe ? z15_cmdq_select_caps(hal, &d->capabilities) : 0;
    d->queue_base = d->ring + ring_bytes;
    d->transient_reserve = C18_TRANSIENT_RESERVE;
    d->cache_floor = Z15_POOL_SIZE;
    if (mode < 0 || (mode && (d->queue_base > Z15_POOL_SIZE - 32u || !z15_cmdq_idle(hal)))) {
        if (error)
            *error = "Qwen requires Phase 18 CMDQ capability and reserved queue DDR";
        c11b_z15_close(d);
        return NULL;
    }
    if ((target == VALENCE_P17 && (wr(d, P17_WEIGHT_CONFIG, 0) ||
                                  wr(d, P17_KV_CONFIG, 0) || error_reg(d))) ||
        ((target == VALENCE_P17 || !hal->observe) && host_write(d, 0, image, count))) {
        if (error)
            *error = "Qwen Z15 register or DDR initialization failed";
        c11b_z15_close(d);
        return NULL;
    }
    d->cmdq = mode;
    if (target == VALENCE_P17) {
        d->resident_image = image;
        d->resident_bytes = count;
    }
    return d;
}

c11b_z15 *c11b_z15_open_target(const ysyx_hal_t *hal, const uint8_t *image, size_t count,
                              valence_target target, const char **error)
{
    return open_device(hal, image, count, target, error, 1);
}

c11b_z15 *c11b_z15_open(const ysyx_hal_t *hal, const uint8_t *image, size_t count,
                       const char **error)
{
    return open_device(hal, image, count, VALENCE_STEP2, error, 0);
}

valence_submission_stats c11b_z15_submission_stats(const c11b_z15 *d)
{
    return d ? d->submissions : (valence_submission_stats){0};
}

z15_cmdq_stats c11b_z15_queue_stats(const c11b_z15 *d)
{
    return d ? d->queued : (z15_cmdq_stats){0};
}

const c11b_ops *c11b_z15_ops(c11b_z15 *d)
{
    return d ? &d->ops : NULL;
}

static void g11b_close(c11b_z15 *d);
static void c22_close(struct c22_fused *f);

void c11b_z15_close(c11b_z15 *d)
{
    if (d) {
        if (d->g11b)
            g11b_close(d);
        z15_cmdq_destroy(d->queue);
        c22_close(d->fused);
        for (unsigned i = 0; i < d->cache_count; ++i)
            z15_cmdq_destroy(d->plans[i].plan);
        free(d->repack_buffer);
        if (d->cmdq && getenv("YSYX_CMDQ_STATS")) {
            z15_cmdq_report(stderr, &d->queued);
            if (d->c18_static)
                fprintf(stderr, "C18 resident_plans=%u resident_cmdq_bytes=%u repacked_planes=%u\n",
                        d->cache_count, Z15_POOL_SIZE - C18_QUEUE_GUARD - d->cache_floor,
                        d->repack_count);
        }
        if (d->g11b)
            fprintf(stderr, "C20_G11B program_upload_B=%" PRIu64 " steady_program_upload_B=%" PRIu64
                    " norm=%" PRIu64 " softmax=%" PRIu64 " top=%" PRIu64 "\n",
                    d->g11b_startup_bytes, d->g11b_program_bytes - d->g11b_startup_bytes, d->g11b_norm_jobs, d->g11b_softmax_jobs, d->g11b_top_jobs);
        free(d->expanded);
        free(d);
    }
}

void c11b_z15_pipeline(c11b_z15 *d, int enable)
{
    if (d)
        d->pipeline = !!enable;
}

int c11b_z15_stats(c11b_z15 *d, ysyx_stats_t *s)
{
    if (!d || !s)
        return -1;
    memset(s, 0, sizeof(*s));
    s->dma_bytes = d->dma_bytes;
    s->dma_operations = d->dma_moves;
    if (ticks(d, Z15_NPU_CYCLES, &s->npu_ticks) || ticks(d, Z15_GPU_CYCLES, &s->gpu_ticks) ||
        ticks(d, Z15_WALL_CYCLES, &s->wall_ticks) || ticks(d, Z15_OVERLAP_CYCLES, &s->npu_gpu_overlap_ticks) ||
        rd(d, Z15_ERROR, &s->abi_error))
        return -1;
    s->invalid_dma_descriptors = !!(s->abi_error & Z15_ERR_DMA_DESC);
    if (d->hal->observe) {
        s->has_observations = 1;
        d->hal->observe(d->hal->ctx, &s->observed);
    } else if (d->turbo) {
        if (ticks(d, V3_DMA_CYCLES, &s->observed.dma_busy_ticks) ||
            ticks(d, V3_DMA_COMPUTE, &s->observed.dma_compute_overlap_ticks) ||
            ticks(d, V3_DMA_TRANSACTIONS, &s->observed.axi_transactions))
            return -1;
        s->has_observations = 1;
    }
    return error_reg(d);
}

uint64_t c11b_z15_vpu_ticks(const c11b_z15 *d) { return d->vpu_ticks; }
uint64_t c11b_z15_peak_bytes(const c11b_z15 *d) { return d->ddr_peak; }
uint64_t c11b_z15_expanded_bytes(const c11b_z15 *d) { return d->expanded_bytes; }

static int residual_q16(void *ctx, int32_t *hidden, const int32_t *delta)
{
    c11b_z15 *d = ctx;
    const unsigned ddr = d->ring + STAGE_DDR;
    const unsigned bytes = QWEN_HIDDEN * sizeof(*hidden);
    return upload(d, A, ddr, hidden, bytes) ||
           upload(d, B, ddr + 8192, delta, bytes) ||
           launch_warps(d, 0x1000, c12_residual_words, sizeof(c12_residual_words) / sizeof(uint32_t),
                        c12_residual_pc, &d->residual_resident) ||
           download(d, A, ddr + VECTOR_OUTPUT, hidden, bytes);
}

#include "c20_qwen_g11b.inc"
#include "c21_p21a_z15.inc"
static int p22_tri_wait(c11b_z15 *d, unsigned mask, const z15_p22_rect rect[3])
{
    if (queue_open(d) || z15_p22_tri(d->queue, d->capabilities, mask, rect))
        return -1;
    d->queue_pending = 1;
    for (unsigned i = 0; i < 3; ++i)
        if (mask & (1u << i)) {
            d->dma_bytes += (uint64_t)rect[i].bytes * rect[i].rows;
            ++d->dma_moves;
        }
    return 0;
}

#include "c21b_p21a_pipeline.inc"
#include "c22_p22b_attention.inc"
#include "c22_fused.inc"

static int p22_q8(void *opaque, unsigned n, const int32_t *x, const void *y,
                  int8_t *a8, int32_t *scales)
{
    c11b_z15 *d = opaque;
    enum { X = 0xc8000, Y = 0xcd000, A8 = 0xd2000, SCALE = 0xd4000 };
    const uint32_t staging = d->ring + 0x10000, result = d->ring + 0x20000;
    const unsigned scale_bytes = n / 16, dma_scale_bytes = (scale_bytes + 31u) & ~31u;
    uint8_t scale_wire[320];
    if (host_write(d, staging, x, n * 4u) || host_write(d, staging + n * 4u, y, n * 4u) ||
        dma(d, staging, X, n * 4u, 0) || dma(d, staging + n * 4u, Y, n * 4u, 0) ||
        queue_open(d) || z15_p22_q8(d->queue, d->capabilities, n == QWEN_HIDDEN ? Z15_P22_RMS : Z15_P22_SWIGLU,
                                   n, X, Y, A8, SCALE))
        return -1;
    d->queue_pending = 1;
    memset(d->config_known + Z15_EW_A / 4, 0, (Z15_EW_FLAGS - Z15_EW_A) / 4 + 1);
    if (dma(d, result, A8, n, 1) || dma(d, result + n, SCALE, dma_scale_bytes, 1) ||
        host_read(d, result, a8, n) || host_read(d, result + n, scale_wire, dma_scale_bytes))
        return -1;
    for (unsigned i = 0; i < scale_bytes; i += 4)
        scales[i / 4] = (int32_t)p22_read_word(scale_wire + i);
    return 0;
}

void c12_z15_p22_chat(c11b_z15 *d, int token_only)
{
    if (d)
        d->p22_chat = !!token_only;
}


int c12_z15_attach(qwen_reference *m, c11b_z15 *d, uint32_t layers)
{
    if (!d || (c14_qwen_block16(m) && (d->target != VALENCE_P17 || c14_qwen_block16(m) < 2)))
        return -1;
    c12_qwen_device ops = {.ctx = d, .project = c11b_z15_project_grouped, .rope = rope_hw,
                          .residual = residual_q16, .project_block16 = c11b_z15_project_block16};
    const char *turbo = getenv("YSYX_QWEN_C16");
    if (d->target == VALENCE_P17 && d->cmdq && c14_qwen_block16(m) == 4 &&
        (!turbo || !strcmp(turbo, "1"))) {
        ops.project_parallel = project_parallel;
        const char *c17 = getenv("YSYX_QWEN_C17");
        d->c17_head = !c17 || !strcmp(c17, "1");
        const char *c18 = getenv("YSYX_QWEN_C18");
        d->c18_static = d->c17_head && (!c18 || !strcmp(c18, "1")) &&
                        d->queue_base <= Z15_POOL_SIZE - C18_QUEUE_GUARD - C18_TRANSIENT_RESERVE;
        if (d->c18_static) {
            d->cache_floor = Z15_POOL_SIZE - C18_QUEUE_GUARD;
            ops.project_block16_wide = project_block16_wide;
            d->p19 = z15_cmdq_p19(d->hal);
            const char *reduce = getenv("YSYX_QWEN_C18B_REDUCE");
            if (reduce && (!strcmp(reduce, "1") || !strcmp(reduce, "2")) && !d->p19) {
                ops.project_block16_reduce = project_block16_reduce;
                d->compact_readback = !strcmp(reduce, "2");
            }
        }
        ops.project_head = project_head;
        ops.head_panel = d->c17_head ? QWEN_VOCAB : C16_HEAD_PANEL;
        ops.project_rows = project_rows;
        ops.project_block16_rows = project_block16_rows;
        ops.project_block16_pair = project_block16_pair;
        ops.rope = NULL;
        ops.residual = NULL;
    }
    const char *mode = getenv("YSYX_EXEC_MODE");
    if (mode && !strcmp(mode, "p20a-coalesced")) {
        if (!d->c18_static || !d->cmdq) {
            fputs("Coalesced DMA requires the Phase 20A S3-H2 static CMDQ path.\n", stderr);
            return -1;
        }
        d->c19_coalesced = 1;
    }
    if (mode && (!strcmp(mode, "p19a") || !strcmp(mode, "p20a-tma"))) {
        uint32_t status = 0;
        if (!d->p19 || rd(d, Z15_TMA_STATUS, &status) || (status & (Z15_TMA_BUSY | Z15_TMA_FAULT))) {
            fputs("TMA replay requires supported S3-H2, idle TMA and a clean error register.\n", stderr);
            return -1;
        }
    }
    const int epilogue = p21a_select(d, m);
    if (epilogue < 0)
        return -1;
    if (epilogue) {
        d->p21a = 1;
        const char *pipeline = getenv("YSYX_P21A_PIPELINE");
        const int fast = d->cmdq && (!pipeline || strcmp(pipeline, "0")) && !getenv("YSYX_P21A_SERIAL");
        ops.epilogue = fast ? p21b_project : p21a_project_serial;
        if (fast) {
            ops.epilogue_pair = p21b_pair;
            d->p22_link = !!(d->capabilities & Z15_CAP_P22_LINK);
            if (d->p22_link && d->cache_floor > Z15_POOL_SIZE - CMDQ_POOL_TAIL_GUARD)
                d->cache_floor = Z15_POOL_SIZE - CMDQ_POOL_TAIL_GUARD;
            if (d->p22_chat && (d->capabilities & Z15_CAP_P22_TOP1))
                ops.p22_head = p21b_head;
            const char *phase22b = getenv("YSYX_P22_B");
            const unsigned p22b_caps = Z15_CAP_P22_LINK | Z15_CAP_P22_TOP1 | Z15_CAP_P22_Q8 |
                                      Z15_CAP_P22_TRI | Z15_CAP_P22_GQA;
            if (d->p22_chat && (!phase22b || strcmp(phase22b, "0")) &&
                (d->capabilities & p22b_caps) == p22b_caps) {
                if (p22_b_pool(d))
                    return -1;
                ops.p22_attention = p22_attention;
                ops.rope = NULL;
                ops.residual = NULL;
                const char *tri = getenv("YSYX_P22_TRI_WEIGHTS");
                d->p22_tri_weights = tri && !strcmp(tri, "1");
                const char *single = getenv("YSYX_P22_SINGLE");
                if (single && !strcmp(single, "1") && !d->p22_tri_weights &&
                    layers == (UINT32_C(1) << (QWEN_LAYERS + 1u)) - 1u)
                    ops.p22_fused = c22_fused_step;
            }
            const char *q8 = getenv("YSYX_P22_Q8");
            if ((d->p22_b || (q8 && !strcmp(q8, "1"))) && (d->capabilities & Z15_CAP_P22_Q8))
                ops.p22_q8 = p22_q8;
        }
        ops.project_parallel = NULL;
        ops.project_rows = NULL;
    }
    const int offload = g11b_select(d);
    if (offload < 0 || (offload && epilogue))
        return -1;
    if (offload) {
        const int guarded = z15_session_guard(&d->g11b_guard, d->hal);
        if (guarded < 0)
            return -1;
        if (guarded)
            d->hal = &d->g11b_guard;
        d->g11b = 1;
        if (g11b_prepare(d))
            return -1;
        ops.g11b_norm = g11b_norm;
        ops.g11b_softmax = g11b_softmax;
        ops.g11b_top = g11b_top;
        ops.project_block16_reduce = NULL;
    }
    return c12_qwen_set_device(m, &ops, layers);
}

int c16_z15_detect(const ysyx_hal_t *hal, valence_target *target, int *turbo)
{
    uint32_t version, capabilities;
    *target = VALENCE_STEP2;
    *turbo = 0;
    if (hal->mmio_read32(hal->ctx, V3_VERSION, &version))
        return 0;
    if (version == Z15_P18_VERSION) {
        if (hal->mmio_read32(hal->ctx, Z15_CAP_FLAGS, &capabilities) ||
            !(capabilities & Z15_CAP_CMDQ))
            return -1;
        *target = VALENCE_P17;
    } else if (version == UINT32_C(0x0c0c0101)) {
        *turbo = 1;
    } else if (version) {
        return -1;
    }
    return 0;
}

int c12_z15_enable_turbo(c11b_z15 *d)
{
    uint32_t version;
    if (!d || d->target != VALENCE_STEP2 || ready(d, 0, Z15_GPU_BUSY | Z15_DMA_BUSY | Z15_NPU_BUSY) ||
        rd(d, V3_VERSION, &version) || version != UINT32_C(0x0c0c0101) || error_reg(d))
        return -1;
    d->turbo = 1;
    return 0;
}
