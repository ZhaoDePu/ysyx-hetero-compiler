#include "z15_p22.h"
#include "z15_regs.h"

#include <assert.h>
#include <string.h>

typedef struct {
    unsigned caps, starts, uploads, count, addr, completed;
    uint8_t ddr[256];
} mock;

static uint64_t word(const uint8_t *src)
{
    uint64_t v = 0;
    for (unsigned i = 0; i < 8; ++i)
        v |= (uint64_t)src[i] << (8 * i);
    return v;
}

static int read_reg(void *opaque, uint32_t reg, uint32_t *v)
{
    mock *m = opaque;
    *v = reg == Z15_CAP_FLAGS ? m->caps : reg == Z15_EXT_VERSION ? Z15_P18_VERSION :
         reg == CMDQ_COMPLETED ? m->completed : reg == CMDQ_STATUS ? (m->starts ? CMDQ_DONE : 0u) : 0;
    return 0;
}

static int write_reg(void *opaque, uint32_t reg, uint32_t v)
{
    mock *m = opaque;
    if (reg == CMDQ_BASE_LO)
        m->addr = v - Z15_POOL_BASE;
    if (reg == CMDQ_COUNT)
        m->count = v;
    if (reg == CMDQ_CTRL && v == CMDQ_START) {
        ++m->starts;
        m->completed = m->count;
        const uint64_t link = word(m->ddr + m->addr + (m->count - 1u) * 8u);
        if (link >> 60 == CMDQ_LINK)
            m->completed += (unsigned)((link >> 40) & 0x7ffffu);
    }
    return 0;
}

static int write_mem(void *opaque, uint32_t at, const void *ptr, size_t n)
{
    mock *m = opaque;
    if (at > sizeof(m->ddr) || n > sizeof(m->ddr) - at)
        return -1;
    ++m->uploads;
    memcpy(m->ddr + at, ptr, n);
    return 0;
}

static int sync_mem(void *opaque, uint32_t at, size_t bytes, int dir)
{
    (void)opaque;
    (void)at;
    (void)bytes;
    (void)dir;
    return 0;
}

static ysyx_hal_t hal_for(mock *m)
{
    return (ysyx_hal_t){.ctx = m, .mmio_read32 = read_reg, .mmio_write32 = write_reg,
                        .ddr_write = write_mem, .cache_sync = sync_mem};
}

typedef struct {
    uint32_t ddr, sram, tag, bytes[4];
} route_sink;

static int append_route(void *opaque, const z15_p22_tma_job *j)
{
    route_sink *sink = opaque;
    assert(j->ddr == sink->ddr && j->sram == sink->sram && j->tag == sink->tag);
    assert(j->port == 0 || j->port == 1 || j->port == 3);
    assert(j->bytes && !(j->bytes & 31u) && j->ddr % 4096u + j->bytes <= 4096u);
    sink->bytes[j->port] += j->bytes;
    sink->ddr += j->bytes;
    sink->sram += j->bytes;
    ++sink->tag;
    return 0;
}

static z15_cmdq_plan *patch_plan(unsigned a, unsigned b, int grow)
{
    z15_cmdq_plan *q = z15_cmdq_create();
    assert(q && !z15_cmdq_allow_p22_link(q, 0x7fff));
    assert(!z15_cmdq_add(q, CMDQ_WRITE, Z15_SCRATCH, a));
    assert(!z15_cmdq_next_link_segment(q));
    assert(!z15_cmdq_add(q, CMDQ_WRITE, Z15_SCRATCH, b));
    if (grow)
        assert(!z15_cmdq_add(q, CMDQ_NOP, 0, 0));
    assert(!z15_cmdq_place_bounded(q, 0, 160));
    return q;
}

static void check_patch(void)
{
    mock m = {.caps = 0x7fff}, other = {.caps = 0x7fff};
    ysyx_hal_t hal = hal_for(&m), foreign = hal_for(&other);
    z15_cmdq_plan *cold = patch_plan(32, 164, 0);
    z15_cmdq_plan *warm = patch_plan(33, 0, 0);
    z15_cmdq_plan *same = patch_plan(33, 0, 0);
    z15_cmdq_plan *grown = patch_plan(33, 0, 1);
    z15_cmdq_stats stats;
    uint64_t patched = 0;
    assert(!z15_cmdq_run(cold, &hal, &stats) && stats.upload_bytes == 40 && stats.starts == 1);
    assert(z15_cmdq_patch_linked(warm, cold, &foreign, &patched) && !patched && !other.uploads);
    m.caps = 0x3ff;
    assert(z15_cmdq_patch_linked(warm, cold, &hal, &patched) && !patched);
    m.caps = 0x7fff;
    assert(!z15_cmdq_patch_linked(warm, cold, &hal, &patched) && patched == 8);
    assert(word(m.ddr) == UINT64_C(0x1000000800000021));
    assert(word(m.ddr + 32) == UINT64_C(0x1000000800000000));
    assert(!z15_cmdq_run(warm, &hal, &stats) && !stats.upload_bytes && stats.starts == 1);
    patched = 0;
    assert(!z15_cmdq_patch_linked(same, warm, &hal, &patched) && !patched);
    assert(!z15_cmdq_run(same, &hal, &stats) && !stats.upload_bytes && stats.starts == 1);
    assert(!z15_cmdq_patch_linked(grown, same, &hal, &patched) && patched > 0);
    assert(!z15_cmdq_run(grown, &hal, &stats) && !stats.upload_bytes && stats.completed == 6);
    z15_cmdq_destroy(grown);
    z15_cmdq_destroy(same);
    z15_cmdq_destroy(warm);
    z15_cmdq_destroy(cold);
}

static void check_deferred_epilogue(void)
{
    const z15_p22_shard good = {0x4000, 0x6000, 0x8000, 0xa000, 0, 256, 1, 1024, 1024, 0};
    struct test_plan {
        mock state;
        z15_cmdq_plan *queue;
        z15_p22_rank rank;
    } sync = {.state.caps = 0x7fff}, deferred = {.state.caps = 0x7fff};
    sync.queue = z15_cmdq_create();
    deferred.queue = z15_cmdq_create();
    assert(sync.queue && deferred.queue);
    assert(!z15_p22_rank_init(&sync.rank, 8, 0));
    assert(!z15_p22_rank_init(&deferred.rank, 8, 0));
    assert(!z15_p22_top1(sync.queue, 0x7fff, &sync.rank, 0, &good));
    assert(z15_p22_top1_begin(deferred.queue, 0x3ff, &deferred.rank, 0, &good));
    assert(!z15_cmdq_count(deferred.queue) && !deferred.rank.next);
    assert(!z15_p22_top1_begin(deferred.queue, 0x7fff, &deferred.rank, 0, &good));
    assert(sync.rank.next == deferred.rank.next);
    assert(z15_cmdq_count(sync.queue) == z15_cmdq_count(deferred.queue) + 1);
    assert(!z15_cmdq_add(deferred.queue, CMDQ_ONE, Z15_STATUS, Z15_NPU_DONE));
    assert(!z15_cmdq_place_bounded(sync.queue, 0, sizeof(sync.state.ddr)));
    assert(!z15_cmdq_place_bounded(deferred.queue, 0, sizeof(deferred.state.ddr)));
    ysyx_hal_t sync_hal = hal_for(&sync.state), deferred_hal = hal_for(&deferred.state);
    z15_cmdq_stats stats;
    assert(!z15_cmdq_run(sync.queue, &sync_hal, &stats));
    assert(!z15_cmdq_run(deferred.queue, &deferred_hal, &stats));
    assert(!memcmp(sync.state.ddr, deferred.state.ddr, sizeof(sync.state.ddr)));
    z15_cmdq_destroy(sync.queue);
    z15_cmdq_destroy(deferred.queue);
}

int main(void)
{
    check_patch();
    check_deferred_epilogue();
    uint64_t link;
    assert(!z15_cmdq_encode_link(0x40000008, 262144, &link) && link == UINT64_C(0x8400000040000008));
    assert(z15_cmdq_encode_link(0x3ffffff8, 1, &link));
    assert(z15_cmdq_encode_link(0x40000004, 1, &link));
    assert(z15_cmdq_encode_link(0x5ffffff8, 2, &link));
    assert(z15_cmdq_encode_link(0x40000000, 262145, &link));
    assert(z15_cmdq_encode_link(0x40000000, 0, &link));

    z15_cmdq_plan *plan = z15_cmdq_create();
    assert(plan != NULL);
    assert(z15_cmdq_allow_p22_link(plan, 0x1ff));
    assert(z15_cmdq_allow_p22_link(plan, 0x3ff));
    assert(!z15_cmdq_allow_p22_link(plan, 0xfff));
    assert(z15_cmdq_add(plan, CMDQ_LINK, 0, Z15_POOL_BASE));
    assert(z15_cmdq_next_link_segment(plan));
    assert(!z15_cmdq_add(plan, CMDQ_NOP, 0, 0));
    assert(!z15_cmdq_next_link_segment(plan));
    assert(!z15_cmdq_add(plan, CMDQ_NOP, 0, 0));
    assert(z15_cmdq_place_bounded(plan, 0, Z15_POOL_SIZE));
    assert(z15_cmdq_place_bounded(plan, 0, 63));
    assert(!z15_cmdq_place_bounded(plan, 0, 64));
    assert(z15_cmdq_batches(plan) == 2 && z15_cmdq_count(plan) == 5);
    mock m = {.caps = 0x1ff};
    ysyx_hal_t hal = hal_for(&m);
    z15_cmdq_stats stats;
    assert(z15_cmdq_run(plan, &hal, &stats) && !m.uploads && !m.starts);
    m.caps = 0x3ff;
    assert(z15_cmdq_run(plan, &hal, &stats) && !m.uploads && !m.starts);
    m.caps = 0xfff;
    assert(!z15_cmdq_run(plan, &hal, &stats) && m.uploads == 2 && stats.completed == 5 && stats.starts == 1);
    assert(word(m.ddr + 8) == UINT64_C(0x8000030040000020));
    assert(word(m.ddr + 40) == UINT64_C(0x4000000000000000));
    assert(word(m.ddr + 48) == UINT64_C(0xf000000000000000));
    z15_cmdq_discard_uploaded_bytes(plan);
    assert(!z15_cmdq_run(plan, &hal, &stats) && !stats.upload_bytes);
    mock other = {.caps = 0xfff};
    ysyx_hal_t foreign = hal_for(&other);
    assert(z15_cmdq_run(plan, &foreign, &stats) && !other.uploads && !other.starts);
    hal.ctx = &other;
    assert(z15_cmdq_run(plan, &hal, &stats) && !other.uploads && !other.starts);
    z15_cmdq_destroy(plan);

    plan = z15_cmdq_create();
    assert(plan != NULL);
    const z15_p22_shard good = {0x4000, 0x6000, 0x8000, 0xa000, 0, 256, 1, 1024, 1024, 0};
    z15_p22_rank rank;
    assert(z15_p22_rank_init(&rank, 4, 1));
    assert(!z15_p22_rank_init(&rank, 8, 0));
    assert(z15_p22_top1(plan, 0x3ff, &rank, 0, &good));
    assert(z15_p22_top1(plan, 0xfff, &rank, 256, &good));
    assert(!rank.next && !z15_cmdq_count(plan));
    assert(!z15_p22_top1(plan, 0xfff, &rank, 0, &good) && rank.next == 256);
    assert(z15_p22_top1(plan, 0xfff, &rank, 0, &good));
    const unsigned before = z15_cmdq_count(plan);
    assert(z15_p22_q8(plan, 0xfff, Z15_P22_RMS, 896, 0, 0x10000, 0x20000, 0x30000));
    assert(z15_p22_q8(plan, 0x1fff, Z15_P22_RMS, 896, 0, 0x10000, 0x20000, 0x20000));
    assert(z15_p22_q8(plan, 0x1fff, Z15_P22_SWIGLU, 96, 0, 0x10000, 0x20000, 0x21000));
    assert(z15_p22_q8(plan, 0x1fff, Z15_P22_RMS, 896, 0, 0x10000, 0x20000, 0x100000));
    assert(z15_cmdq_count(plan) == before);
    assert(!z15_p22_q8(plan, 0x1fff, Z15_P22_RMS, 896, 0, 0x10000, 0x20000, 0x30000));
    z15_p22_attention attention = {0};
    assert(z15_p22_gqa_begin(plan, 0x1fff, &attention, 0x200, 481, 0));
    assert(!z15_p22_gqa_begin(plan, 0x7fff, &attention, 0x200, 481, 13));
    assert(z15_p22_gqa_tile(plan, 0x7fff, &attention, 0x10000, 0x400, 0, 480, 1));
    assert(z15_p22_gqa_tile(plan, 0x7fff, &attention, 0x10000, 0x400, 0, 481, 0));
    assert(!z15_p22_gqa_tile(plan, 0x7fff, &attention, 0x10000, 0x400, 0, 480, 0));
    assert(!z15_p22_gqa_tile(plan, 0x7fff, &attention, 0x10000, 0x400, 480, 1, 0));
    assert(!z15_p22_gqa_tile(plan, 0x7fff, &attention, 0x10000, 0x400, 0, 480, 1));
    assert(!z15_p22_gqa_tile(plan, 0x7fff, &attention, 0x10000, 0x400, 480, 1, 1));
    assert(!attention.valid);
    z15_p22_rect rect[3] = {{0x40100000, 0, 32, 1, 32, 32, 1, 0},
                            {0x40100000, 32, 32, 1, 32, 32, 2, 1}, {0}};
    assert(z15_p22_tri(plan, 0x7fff, 3, rect));
    rect[1].ddr += 32;
    assert(z15_p22_tri(plan, 0x1fff, 3, rect));
    assert(!z15_p22_tri(plan, 0x7fff, 3, rect));
    z15_cmdq_destroy(plan);
    const uint16_t weights[] = {1, 1, 1};
    z15_p22_tma_job span = {Z15_POOL_BASE, 0x8000, 24576, 31, 0, 0};
    route_sink sink = {span.ddr, span.sram, span.tag, {0}};
    const z15_p22_extensions backend = {.ctx = &sink, .tma = append_route};
    assert(!z15_p22_route_weights(&backend, &span, weights));
    assert(sink.bytes[0] == 8192 && sink.bytes[1] == 8192 && sink.bytes[3] == 8192);
    span.sram = 0xfffe0;
    assert(z15_p22_route_weights(&backend, &span, weights));
    span.sram = 0x8000;
    span.tag = UINT32_MAX;
    assert(z15_p22_route_weights(&backend, &span, weights));
    puts("C22_UNIT PASS wire fields, legacy caps, arena, ownership, rank sequence, Q8 extents, HP3 stripe plan and resident LINK patches");
    return 0;
}
