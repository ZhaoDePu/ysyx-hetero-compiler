#define _POSIX_C_SOURCE 200809L
#include "z15_cmdq.h"
#include "z15_regs.h"

#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    size_t first, count;
    uint32_t offset;
    const uint8_t *image;
    size_t image_bytes;
} batch_t;

struct z15_cmdq_plan {
    uint8_t *bytes;
    size_t count, capacity;
    batch_t *batches;
    size_t batch_count, batch_capacity;
    const uint8_t *image, *loaded_image;
    size_t image_bytes, loaded_bytes, first;
    uint32_t ddr_end;
    int placed, uploaded, p19, p21a, linked, sealed, tri;
    const ysyx_hal_t *linked_owner;
    const void *linked_owner_ctx;
};

static int writable(uint32_t reg, uint32_t value)
{
    return reg == Z15_SCRATCH || (reg == Z15_CTRL && !(value & 1u)) ||
           (reg >= 0x20 && reg <= 0x30) || (reg >= 0x40 && reg <= 0x44) ||
           (reg >= 0x60 && reg <= 0x98) || (reg >= 0xa0 && reg <= 0xd8) ||
           (reg >= 0x1000 && reg <= 0x18fc) || (reg >= 0x1c00 && reg <= 0x1ffc);
}

int z15_cmdq_validate(uint64_t word)
{
    const uint32_t value = (uint32_t)word;
    const uint32_t reg = (uint16_t)(word >> 32);
    switch (word >> 60) {
    case CMDQ_NOP:
    case CMDQ_IDLE:
    case CMDQ_END:
        return (word << 4) ? 4 : 0;
    case CMDQ_WRITE:
    case CMDQ_ZERO:
    case CMDQ_ONE:
        if ((word >> 48) & 0xfffu)
            return 4;
        if (reg & 3u)
            return 5;
        if ((word >> 60) == CMDQ_WRITE)
            return writable(reg, value) ? 0 : 5;
        return (reg == Z15_STATUS || reg == Z15_ERROR || reg == Z15_GPU_SLOTS) ? 0 : 5;
    default:
        return 4;
    }
}

int z15_cmdq_allow_p22_link(z15_cmdq_plan *plan, uint32_t caps)
{
    const unsigned required = Z15_CAP_CMDQ | Z15_CAP_P22_LINK;
    if (!plan || plan->count || plan->placed || (caps & required) != required)
        return -1;
    plan->linked = 1;
    return 0;
}

int z15_cmdq_allow_p22_tri(z15_cmdq_plan *plan, uint32_t caps)
{
    const unsigned required = Z15_CAP_CMDQ | Z15_CAP_P22_TRI;
    if (!plan || plan->placed || plan->sealed || (caps & required) != required)
        return -1;
    plan->tri = 1;
    return 0;
}

static int tri_word(z15_cmdq_op op, unsigned reg, unsigned value)
{
    if ((reg & 3u) || reg < 0x300u || reg > 0x3d0u)
        return 0;
    if (reg < 0x3c0u) {
        const unsigned field = (reg - 0x300u) & 63u;
        return op == CMDQ_WRITE ? field <= 0x18u :
               (op == CMDQ_ZERO || op == CMDQ_ONE) && field <= 0x38u;
    }
    if (op == CMDQ_WRITE)
        return reg == 0x3c0u && (value & 7u) && !(value & ~0x77u) &&
               !((value >> 4) & ~(value & 7u));
    return op == CMDQ_ZERO || op == CMDQ_ONE;
}

int z15_cmdq_encode_link(uint32_t address, uint32_t count, uint64_t *word)
{
    const uint64_t end = (uint64_t)address + (uint64_t)count * 8u;
    if (!word || (address & 7u) || address < Z15_POOL_BASE || !count ||
        count > CMDQ_LIMIT || end > (uint64_t)Z15_POOL_BASE + Z15_POOL_SIZE)
        return -1;
    *word = (uint64_t)CMDQ_LINK << 60 | (uint64_t)count << 40 | address;
    return 0;
}

static unsigned hardware_capabilities(const ysyx_hal_t *hal)
{
    uint32_t ext, cap;
    if (hal->mmio_read32(hal->ctx, Z15_EXT_VERSION, &ext) || ext != Z15_P18_VERSION ||
        hal->mmio_read32(hal->ctx, Z15_CAP_FLAGS, &cap))
        return 0;
    return cap;
}

static unsigned tma_required(const char *mode)
{
    if (mode && !strcmp(mode, "p19a"))
        return Z15_CAP_P19A | Z15_CAP_CMDQ;
    if (mode && !strcmp(mode, "p20a-tma"))
        return Z15_CAP_P19A | Z15_CAP_CMDQ | Z15_CAP_DUAL_HP1;
    return 0;
}

int z15_cmdq_select_caps(const ysyx_hal_t *hal, unsigned *result)
{
    const char *mode = getenv("YSYX_EXEC_MODE");
    if (mode && !strcmp(mode, "mmio"))
        return 0;
    const unsigned cap = hardware_capabilities(hal);
    if (result)
        *result = cap;
    const unsigned required = tma_required(mode);
    if (required)
        return (cap & required) == required ? 1 : -1;
    if (mode && !strcmp(mode, "p20a-coalesced")) {
        const unsigned dual_cmdq = Z15_CAP_DUAL_HP1 | Z15_CAP_CMDQ;
        return (cap & dual_cmdq) == dual_cmdq ? 1 : -1;
    }
    const int forced = mode && (!strcmp(mode, "cmdq") || !strcmp(mode, "p18b"));
    return cap & Z15_CAP_CMDQ ? 1 : forced ? -1 : 0;
}

int z15_cmdq_select(const ysyx_hal_t *hal)
{
    return z15_cmdq_select_caps(hal, NULL);
}

int z15_cmdq_p19(const ysyx_hal_t *hal)
{
    const char *mode = getenv("YSYX_EXEC_MODE");
    /* TMA is an explicit comparison path until the frozen wall gate passes. */
    const unsigned required = tma_required(mode);
    return required && (hardware_capabilities(hal) & required) == required;
}

void z15_cmdq_allow_p19(z15_cmdq_plan *plan)
{
    plan->p19 = 1;
}

void z15_cmdq_allow_p21a(z15_cmdq_plan *plan)
{
    plan->p21a = 1;
}

static int p19_word(z15_cmdq_op op, unsigned reg, unsigned value)
{
    if (op == CMDQ_SIGNAL || op == CMDQ_CONSUME || op == CMDQ_RESET)
        return reg < 8 && !value;
    if (reg & 3u)
        return 0;
    if (op == CMDQ_WRITE)
        return (reg >= Z15_TMA_DDR && reg <= Z15_TMA_CTRL) || reg == Z15_NPU_BIND || reg == Z15_VPU_BIND;
    return (op == CMDQ_ONE || op == CMDQ_ZERO) &&
           (reg == Z15_TMA_STATUS || reg == Z15_TMA_ERR || reg == 0x1c8 || reg == 0x1cc);
}

int z15_cmdq_idle(const ysyx_hal_t *hal)
{
    uint32_t status;
    return !hal->mmio_read32(hal->ctx, CMDQ_STATUS, &status) &&
           !(status & (CMDQ_BUSY | CMDQ_ERROR));
}

z15_cmdq_plan *z15_cmdq_create(void)
{
    return calloc(1, sizeof(z15_cmdq_plan));
}

void z15_cmdq_reset(z15_cmdq_plan *plan)
{
    const z15_cmdq_plan storage = {
        .bytes = plan->bytes, .capacity = plan->capacity,
        .batches = plan->batches, .batch_capacity = plan->batch_capacity, .p19 = plan->p19, .p21a = plan->p21a, .linked = plan->linked, .tri = plan->tri
    };
    *plan = storage;
}

void z15_cmdq_destroy(z15_cmdq_plan *plan)
{
    if (plan) {
        free(plan->bytes);
        free(plan->batches);
        free(plan);
    }
}

static void store_word(uint8_t *dst, uint64_t word)
{
    for (unsigned i = 0; i < 8; ++i)
        dst[i] = (uint8_t)(word >> (i * 8u));
}

static int append(z15_cmdq_plan *plan, uint64_t word)
{
    if (plan->count == plan->capacity) {
        const size_t max_words = Z15_POOL_SIZE / 8u;
        size_t capacity = plan->capacity ? plan->capacity * 2u : 1024u;
        if (capacity > max_words)
            return -1;
        uint8_t *bytes = realloc(plan->bytes, capacity * 8u);
        if (!bytes)
            return -1;
        plan->bytes = bytes;
        plan->capacity = capacity;
    }
    store_word(plan->bytes + plan->count++ * 8u, word);
    return 0;
}

static int seal(z15_cmdq_plan *plan, int fence)
{
    if (plan->count == plan->first)
        return 0;
    if (plan->batch_count == plan->batch_capacity) {
        size_t capacity = plan->batch_capacity ? plan->batch_capacity * 2u : 8u;
        batch_t *batches = realloc(plan->batches, capacity * sizeof(*batches));
        if (!batches)
            return -1;
        plan->batches = batches;
        plan->batch_capacity = capacity;
    }
    if ((!plan->linked || fence) && append(plan, (uint64_t)CMDQ_IDLE << 60))
        return -1;
    if (append(plan, (uint64_t)CMDQ_END << 60))
        return -1;
    plan->batches[plan->batch_count++] = (batch_t){
        .first = plan->first, .count = plan->count - plan->first,
        .image = plan->image, .image_bytes = plan->image_bytes
    };
    plan->first = plan->count;
    return 0;
}

int z15_cmdq_next_link_segment(z15_cmdq_plan *plan)
{
    if (!plan || !plan->linked || plan->placed || plan->sealed || plan->count == plan->first)
        return -1;
    return seal(plan, 0);
}

static int finish_plan(z15_cmdq_plan *plan)
{
    if (plan->sealed)
        return 0;
    if (plan->linked && plan->count - plan->first == CMDQ_LIMIT - 1u && seal(plan, 0))
        return -1;
    if (plan->linked && plan->batch_count && plan->count == plan->first) {
        if (append(plan, (uint64_t)CMDQ_IDLE << 60) || seal(plan, 0))
            return -1;
    } else if (seal(plan, 1)) {
        return -1;
    }
    plan->sealed = plan->linked;
    return 0;
}

int z15_cmdq_add(z15_cmdq_plan *plan, z15_cmdq_op op, uint32_t reg, uint32_t value)
{
    if (plan->placed || plan->sealed || reg > UINT16_MAX || (unsigned)op >= CMDQ_END || op == CMDQ_LINK)
        return -1;
    const unsigned reserve = plan->linked ? 1u : 2u;
    const uint64_t word = (uint64_t)op << 60 | (uint64_t)reg << 32 | value;
    if ((z15_cmdq_validate(word) && !(plan->tri && tri_word(op, reg, value)) && !(plan->p19 && p19_word(op, reg, value)) &&
         !(plan->p21a && op == CMDQ_WRITE && !(reg & 3u) && reg >= Z15_GS_DOT_STRIDE && reg <= Z15_GS_WINDOW)) ||
        (plan->count - plan->first == CMDQ_LIMIT - reserve && seal(plan, 0)))
        return -1;
    return append(plan, word);
}

int z15_cmdq_image(z15_cmdq_plan *plan, const uint8_t *image, size_t size)
{
    if (plan->placed || plan->sealed || !image || !size || size > Z15_PROGRAM_BYTES || (size & 3u))
        return -1;
    if (plan->linked && (plan->image || plan->batch_count))
        return plan->image && size == plan->image_bytes && !memcmp(image, plan->image, size) ? 0 : -1;
    if (plan->image && seal(plan, 1))
        return -1;
    plan->image = image;
    plan->image_bytes = size;
    return 0;
}

size_t z15_cmdq_batches(const z15_cmdq_plan *plan)
{
    return plan->batch_count;
}

unsigned z15_cmdq_count(const z15_cmdq_plan *plan)
{
    return (unsigned)plan->count;
}

int z15_cmdq_place_bounded(z15_cmdq_plan *plan, uint32_t base, uint32_t limit)
{
    const unsigned pool_end = Z15_POOL_SIZE - (plan->linked ? CMDQ_POOL_TAIL_GUARD : 0);
    if (plan->placed || base > limit || limit > pool_end || finish_plan(plan) ||
        (plan->linked && (!plan->batch_count || plan->batch_count - 1u > CMDQ_LINK_LIMIT)))
        return -1;
    /* The fetcher can read a full aligned beat at either segment edge. */
    if (plan->linked && (base & 31u))
        return -1;
    uint64_t cursor = ((uint64_t)base + 31u) & ~UINT64_C(31);
    if (cursor > limit)
        return -1;
    for (size_t i = 0; i < plan->batch_count; ++i) {
        batch_t *batch = plan->batches + i;
        uint64_t end = (cursor + batch->count * 8u + 31u) & ~UINT64_C(31);
        if (end > limit)
            return -1;
        batch->offset = (uint32_t)cursor;
        cursor = end;
    }
    if (plan->linked)
        for (size_t i = 1; i < plan->batch_count; ++i) {
            const batch_t *prev = plan->batches + i - 1, *next = plan->batches + i;
            uint64_t link;
            if (z15_cmdq_encode_link(Z15_POOL_BASE + next->offset, (uint32_t)next->count, &link))
                return -1;
            store_word(plan->bytes + (prev->first + prev->count - 1u) * 8u, link);
        }
    plan->ddr_end = (uint32_t)cursor;
    plan->placed = 1;
    return 0;
}

int z15_cmdq_place(z15_cmdq_plan *plan, uint32_t base)
{
    return z15_cmdq_place_bounded(plan, base, Z15_POOL_SIZE -
                                  (plan->linked ? CMDQ_POOL_TAIL_GUARD : 0));
}

int z15_cmdq_place_tail(z15_cmdq_plan *plan, uint32_t low, uint32_t *upper)
{
    if (plan->placed || low > *upper || (*upper & 31u) || finish_plan(plan))
        return -1;
    size_t bytes = 0;
    for (size_t i = 0; i < plan->batch_count; ++i)
        bytes += (plan->batches[i].count * 8u + 31u) & ~(size_t)31;
    if (bytes > *upper - low)
        return -1;
    const uint32_t base = *upper - (uint32_t)bytes;
    if (z15_cmdq_place_bounded(plan, base, *upper))
        return -1;
    *upper = base;
    return 0;
}

void z15_cmdq_discard_uploaded_bytes(z15_cmdq_plan *plan)
{
    if (plan->uploaded) {
        free(plan->bytes);
        plan->bytes = NULL;
        plan->capacity = 0;
    }
}

static int rd(const ysyx_hal_t *hal, z15_cmdq_stats *s, uint32_t reg, uint32_t *value)
{
    ++s->reads;
    return hal->mmio_read32(hal->ctx, reg, value);
}

static int wr(const ysyx_hal_t *hal, z15_cmdq_stats *s, uint32_t reg, uint32_t value)
{
    ++s->writes;
    return hal->mmio_write32(hal->ctx, reg, value);
}

static int wait_clear(const ysyx_hal_t *hal, z15_cmdq_stats *s, uint32_t reg,
                      uint32_t busy, uint32_t *value)
{
    struct timespec start, now;
    if (clock_gettime(CLOCK_MONOTONIC, &start))
        return -1;
    for (unsigned i = 0; i < 50000000u; ++i) {
        if (rd(hal, s, reg, value))
            return -1;
        if (!(*value & busy))
            return 0;
        if (!hal->observe && i >= 2u) {
            const struct timespec pause = {0, 50000};
            if (clock_gettime(CLOCK_MONOTONIC, &now) ||
                now.tv_sec - start.tv_sec > 30 ||
                (now.tv_sec - start.tv_sec == 30 && now.tv_nsec >= start.tv_nsec))
                return -1;
            (void)nanosleep(&pause, NULL);
        }
    }
    return -1;
}

static int upload_image(z15_cmdq_plan *plan, const batch_t *b, const ysyx_hal_t *hal,
                        z15_cmdq_stats *s)
{
    if (!b->image || (b->image_bytes == plan->loaded_bytes &&
                      !memcmp(b->image, plan->loaded_image, b->image_bytes)))
        return 0;
    uint32_t status;
    if (wait_clear(hal, s, Z15_STATUS, Z15_GPU_BUSY, &status) ||
        !(status & Z15_LOCKED) || (status & Z15_HAS_ERROR))
        return -1;
    for (size_t i = 0; i < b->image_bytes; i += 4u) {
        const uint8_t *p = b->image + i;
        uint32_t word = (uint32_t)p[0] | (uint32_t)p[1] << 8 |
                        (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
        if (wr(hal, s, Z15_PROGRAM + (uint32_t)i, word))
            return -1;
    }
    plan->loaded_image = b->image;
    plan->loaded_bytes = b->image_bytes;
    return 0;
}

static int submit(const ysyx_hal_t *hal, const batch_t *b, uint32_t retired, int tri, z15_cmdq_stats *s)
{
    uint32_t lo, hi;
    if (wr(hal, s, CMDQ_BASE_LO, Z15_POOL_BASE + b->offset) ||
        wr(hal, s, CMDQ_BASE_HI, 0) || wr(hal, s, CMDQ_COUNT, (uint32_t)b->count))
        return -1;
    __sync_synchronize();
    ++s->starts;
    const int start = wr(hal, s, CMDQ_CTRL, CMDQ_START);
    const int wait = wait_clear(hal, s, CMDQ_STATUS, CMDQ_BUSY, &s->status);
    const int queue_error = rd(hal, s, CMDQ_ERR_CODE, &s->code);
    const int legacy_error = rd(hal, s, Z15_ERROR, &s->legacy_error);
    const int completed = rd(hal, s, CMDQ_COMPLETED, &s->completed);
    if (start || wait || queue_error || legacy_error || completed ||
        !(s->status & CMDQ_DONE) || (s->status & CMDQ_ERROR) ||
        s->code || s->legacy_error || s->completed != retired) {
        uint32_t ignored;
        if (!wr(hal, s, CMDQ_CTRL, CMDQ_CLEAR)) {
            (void)wait_clear(hal, s, CMDQ_STATUS, CMDQ_BUSY, &ignored);
            if (tri)
                (void)wait_clear(hal, s, 0x3c0u, 7u, &ignored);
            (void)wait_clear(hal, s, Z15_STATUS,
                             Z15_NPU_BUSY | Z15_GPU_BUSY | Z15_DMA_BUSY, &ignored);
        }
        return -1;
    }
    /* The ABI freezes both halves when BUSY falls. */
    if (rd(hal, s, CMDQ_CYCLES + 4, &hi) || rd(hal, s, CMDQ_CYCLES, &lo))
        return -1;
    s->cycles += (uint64_t)hi << 32 | lo;
    s->commands += s->completed;
    return 0;
}

int z15_cmdq_run(z15_cmdq_plan *plan, const ysyx_hal_t *hal, z15_cmdq_stats *s)
{
    memset(s, 0, sizeof(*s));
    s->ddr_end = plan->ddr_end;
    const unsigned required = Z15_CAP_CMDQ | (plan->linked ? Z15_CAP_P22_LINK : 0u) |
                              (plan->tri ? Z15_CAP_P22_TRI : 0u);
    if ((plan->linked || plan->tri) && ((plan->linked_owner && (plan->linked_owner != hal || plan->linked_owner_ctx != hal->ctx)) ||
                         (hardware_capabilities(hal) & required) != required))
        return -1;
    if (!plan->placed || rd(hal, s, CMDQ_STATUS, &s->status) ||
        (s->status & (CMDQ_BUSY | CMDQ_ERROR)))
        return -1;
    if (!plan->uploaded) {
        for (size_t i = 0; i < plan->batch_count; ++i) {
            const batch_t *b = plan->batches + i;
            const size_t length = b->count * 8u;
            if (hal->ddr_write(hal->ctx, b->offset, plan->bytes + b->first * 8u, length) ||
                hal->cache_sync(hal->ctx, b->offset, length, YSYX_SYNC_FOR_DEVICE))
                return -1;
            s->upload_bytes += length;
        }
        plan->uploaded = 1;
        if (plan->linked) {
            plan->linked_owner = hal;
            plan->linked_owner_ctx = hal->ctx;
        }
    }
    if (plan->linked)
        return upload_image(plan, plan->batches, hal, s) ||
               submit(hal, plan->batches, (uint32_t)plan->count, plan->tri, s) ? -1 : 0;
    for (size_t i = 0; i < plan->batch_count; ++i) {
        const batch_t *b = plan->batches + i;
        if (upload_image(plan, b, hal, s) || submit(hal, b, (uint32_t)b->count, plan->tri, s))
            return -1;
    }
    return 0;
}

int z15_cmdq_patch_linked(z15_cmdq_plan *next, z15_cmdq_plan *previous,
                          const ysyx_hal_t *hal, uint64_t *bytes)
{
    if (!previous)
        return 0;
    if (!next || !hal || !bytes || next == previous || !next->placed ||
        !next->linked || next->uploaded || !next->bytes ||
        !previous->bytes || !previous->uploaded || !previous->linked ||
        previous->linked_owner != hal || previous->linked_owner_ctx != hal->ctx ||
        next->batches[0].offset != previous->batches[0].offset ||
        next->image || previous->image)
        return -1;
    const unsigned caps = Z15_CAP_CMDQ | Z15_CAP_P22_LINK |
                          (next->tri ? Z15_CAP_P22_TRI : 0u);
    if ((hardware_capabilities(hal) & caps) != caps || !z15_cmdq_idle(hal))
        return -1;

    previous->uploaded = 0;
    for (size_t i = 0; i < next->batch_count; ++i) {
        const batch_t *b = next->batches + i;
        const batch_t *last = i < previous->batch_count ? previous->batches + i : NULL;
        const uint8_t *now = next->bytes + b->first * 8u;
        const size_t common = !last || last->offset != b->offset ? 0 :
                              last->count < b->count ? last->count : b->count;
        const uint8_t *old = common ? previous->bytes + last->first * 8u : NULL;
        uint32_t first = 0, limit = 0;
        for (size_t j = 0; j < common; ++j, now += 8, old += 8) {
            if (!memcmp(now, old, 8))
                continue;
            const uint32_t at = b->offset + (uint32_t)(j * 8u);
            const unsigned length = memcmp(now + 4, old + 4, 4) ? 8u : 4u;
            if (limit && (first >> 12) != (at >> 12)) {
                if (hal->cache_sync(hal->ctx, first, limit - first, YSYX_SYNC_FOR_DEVICE))
                    return -1;
                limit = 0;
            }
            if (hal->ddr_write(hal->ctx, at, now, length))
                return -1;
            if (!limit)
                first = at;
            limit = at + length;
            *bytes += length;
        }
        if (limit && hal->cache_sync(hal->ctx, first, limit - first, YSYX_SYNC_FOR_DEVICE))
            return -1;
        if (common < b->count) {
            const uint32_t at = b->offset + (uint32_t)(common * 8u);
            const size_t length = (b->count - common) * 8u;
            if (hal->ddr_write(hal->ctx, at, now, length) ||
                hal->cache_sync(hal->ctx, at, length, YSYX_SYNC_FOR_DEVICE))
                return -1;
            *bytes += length;
        }
    }
    next->uploaded = 1;
    next->linked_owner = hal;
    next->linked_owner_ctx = hal->ctx;
    return 0;
}

void z15_cmdq_report(FILE *out, const z15_cmdq_stats *s)
{
    fprintf(out, "CMDQ starts=%" PRIu64 " commands=%" PRIu64 " cycles=%" PRIu64
            " arm_reads=%" PRIu64 " arm_writes=%" PRIu64 " upload_bytes=%" PRIu64
            " status=0x%x completed=%u code=%u abi_error=0x%x\n",
            s->starts, s->commands, s->cycles, s->reads, s->writes,
            s->upload_bytes, s->status, s->completed, s->code, s->legacy_error);
}
