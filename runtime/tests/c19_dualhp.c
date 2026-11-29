#define _POSIX_C_SOURCE 200809L
#include "z15_cmdq.h"
#include "z15_dualhp.h"
#include "z15_exec_option.h"
#include "z15_regs.h"

#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../ysyx_rt.c"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)
typedef struct {
    uint32_t flags, ctrl, errors, status, tma, queue, slots, reads;
    unsigned mode_writes, aperture_reads, illegal_write, raw_closed;
    uint32_t history[8];
} model;

int __wrap_clock_gettime(clockid_t clock, struct timespec *time)
{
    static time_t seconds;
    (void)clock;
    time->tv_sec = seconds += 11;
    time->tv_nsec = 0;
    return 0;
}

static int read_word(void *ctx, uint32_t reg, uint32_t *value)
{
    model *m = ctx;
    m->aperture_reads += reg >= Z15_DUAL_HP_CTRL && reg <= Z15_HP1_ERRORS;
    switch (reg) {
    case Z15_MAGIC: *value = Z15_MAGIC_VALUE; break;
    case Z15_VERSION: *value = Z15_VERSION_VALUE; break;
    case Z15_EXT_VERSION: *value = Z15_P18_VERSION; break;
    case Z15_CAP_FLAGS: *value = m->flags; break;
    case Z15_STATUS: *value = Z15_LOCKED | m->status; break;
    case CMDQ_STATUS: *value = m->queue; break;
    case Z15_TMA_STATUS: *value = m->tma; break;
    case Z15_GPU_SLOTS: *value = m->slots; break;
    case Z15_DUAL_HP_CTRL: *value = m->ctrl; break;
    case Z15_HP1_ERRORS: *value = m->errors; break;
    case Z15_HP1_READ_BEATS: *value = m->reads; break;
    default: *value = 0; break;
    }
    return 0;
}

static int write_word(void *ctx, uint32_t reg, uint32_t value)
{
    model *m = ctx;
    if (reg != Z15_DUAL_HP_CTRL)
        return 0;
    if (value & ~3u || m->status || m->queue || m->tma || m->slots || (m->ctrl & Z15_DUAL_HP_BUSY)) {
        ++m->illegal_write;
        return -1;
    }
    m->history[m->mode_writes++] = value;
    m->ctrl = (m->ctrl & Z15_DUAL_HP_FAULT) | value;
    return 0;
}

static void close_device(void *ctx)
{
    model *m = ctx;
    m->raw_closed++;
}

static ysyx_hal_t device(model *m)
{
    return (ysyx_hal_t){.ctx = m, .mmio_read32 = read_word, .mmio_write32 = write_word, .close = close_device};
}

static int coalesce_checks(void)
{
    uint8_t moves[3][24] = {
        {[0] = DMA_LOAD, [13] = 16, [16] = 2},
        {[0] = DMA_LOAD, [5] = 16, [9] = 16, [13] = 16, [16] = 2},
        {[0] = DMA_STORE, [5] = 32, [9] = 32, [13] = 16, [16] = 2}
    };
    uint8_t commands[5][16] = {{DMA}, {WAIT_DMA}, {DMA, 0, 0, 0, 1}, {WAIT_DMA}, {DMA, 0, 0, 0, 2}};
    const ysyx_program_t program = {.sections = {
        [COMMANDS] = {commands[0], 5, sizeof(commands)},
        [MOVES] = {moves[0], 3, sizeof(moves)}
    }};
    run_t run = {.program = &program, .pending = {UINT32_MAX, UINT32_MAX}};
    uint32_t cursor = 0;
    CHECK(dma_extent(&run, 0, &cursor, 5) == 4096 && cursor == 0);
    run.coalesce_dma = 1;
    CHECK(dma_extent(&run, 0, &cursor, 5) == Z15_DUAL_HP_MIN_BYTES && cursor == 2);
    cursor = 0;
    run.pending[1] = 1;
    CHECK(dma_extent(&run, 0, &cursor, 5) == 4096 && cursor == 0);
    run.pending[1] = UINT32_MAX;
    moves[0][9] = 0xf0;
    moves[0][10] = 0x0f;
    moves[1][9] = 0;
    moves[1][10] = 0x10;
    CHECK(dma_extent(&run, 0, &cursor, 5) == 4096 && cursor == 0);
    return 0;
}

int main(void)
{
    CHECK(!coalesce_checks());
    const uint32_t flags = Z15_CAP_P19A | Z15_CAP_CMDQ | Z15_CAP_DUAL_HP1;
    model m = {.flags = flags};
    ysyx_hal_t hal = device(&m);
    const char *error = NULL;
    CHECK(!unsetenv("YSYX_DUAL_HP"));
    CHECK(!z15_dualhp_attach(&hal, 0, &error) && !m.aperture_reads && !m.mode_writes);
    CHECK(!setenv("YSYX_DUAL_HP", "auto", 1) && !unsetenv("YSYX_DUAL_HP_READY"));
    CHECK(!z15_dualhp_attach(&hal, 0, &error) && !m.aperture_reads && !m.mode_writes);
    CHECK(!setenv("YSYX_DUAL_HP", "on", 1));
    m.flags = flags & ~Z15_CAP_DUAL_HP1;
    CHECK(z15_dualhp_attach(&hal, 0, &error) && strstr(error, "UNSUPPORTED"));
    CHECK(!m.aperture_reads && !m.mode_writes);
    m.flags = flags;
    CHECK(!z15_dualhp_attach(&hal, 0, &error) && m.ctrl == 1 && m.mode_writes == 1);
    m.status = Z15_NPU_BUSY;
    CHECK(z15_dualhp_set(&hal, 3) && m.mode_writes == 1);
    m.status = 0;
    m.queue = CMDQ_BUSY;
    CHECK(z15_dualhp_set(&hal, 3) && m.mode_writes == 1);
    m.queue = 0;
    m.tma = Z15_TMA_BUSY;
    CHECK(z15_dualhp_set(&hal, 3) && m.mode_writes == 1);
    m.tma = 0;
    m.slots = Z15_GPU_PENDING;
    CHECK(z15_dualhp_set(&hal, 3) && m.mode_writes == 1);
    m.slots = 0;
    CHECK(z15_dualhp_set(&hal, 4) && z15_dualhp_set(&hal, 2) && m.mode_writes == 1);
    CHECK(hal.mmio_write32(hal.ctx, Z15_DUAL_HP_CTRL, 1) && m.mode_writes == 1);
    CHECK(z15_cmdq_validate((UINT64_C(1) << 60) | ((uint64_t)Z15_DUAL_HP_CTRL << 32) | 1));
    CHECK(!z15_dualhp_set(&hal, 3) && m.mode_writes == 3 && !m.history[1] && m.history[2] == 3);
    z15_hp1_stats before, after;
    m.reads = UINT32_MAX - 2u;
    CHECK(!z15_dualhp_stats(&hal, &before) && before.mode == 3);
    m.reads = 4;
    CHECK(!z15_dualhp_stats(&hal, &after) && after.reads - before.reads == 7);
    m.errors = 9;
    m.ctrl |= Z15_DUAL_HP_FAULT;
    uint32_t value;
    CHECK(hal.mmio_read32(hal.ctx, Z15_ERROR, &value));
    CHECK(z15_dualhp_stats(&hal, &after) && after.errors == 9);
    CHECK(z15_dualhp_finish(&hal) && !(m.ctrl & 3u) && m.mode_writes == 4 && !m.illegal_write);
    hal.close(hal.ctx);
    CHECK(m.raw_closed == 1);

    model stopped = {.flags = flags};
    hal = device(&stopped);
    CHECK(!setenv("YSYX_DUAL_HP", "auto", 1) && !setenv("YSYX_DUAL_HP_READY", "1", 1));
    CHECK(!z15_dualhp_attach_policy(&hal, 0, 0, &error) && !stopped.aperture_reads && !stopped.mode_writes);
    CHECK(!setenv("YSYX_EXEC_MODE", "mmio", 1));
    CHECK(!z15_dualhp_attach_policy(&hal, 0, 1, &error) && !stopped.aperture_reads && !stopped.mode_writes);
    CHECK(!unsetenv("YSYX_EXEC_MODE"));
    CHECK(!z15_dualhp_attach(&hal, 0, &error) && stopped.ctrl == 1);
    CHECK(!raise(SIGINT) && z15_dualhp_interrupted());
    CHECK(!raise(SIGTERM) && z15_dualhp_interrupted());
    CHECK(hal.mmio_write32(hal.ctx, Z15_CTRL, Z15_START_DMA));
    hal.close(hal.ctx);
    CHECK(!stopped.ctrl && stopped.mode_writes == 2 && stopped.raw_closed == 1);
    CHECK(!z15_dualhp_interrupted());

    model guarded = {.flags = flags};
    hal = device(&guarded);
    ysyx_hal_t guard = {0};
    CHECK(z15_session_guard(&guard, &hal) == 1 && !guarded.aperture_reads && !guarded.mode_writes);
    CHECK(!raise(SIGINT) && z15_dualhp_interrupted());
    CHECK(guard.mmio_write32(guard.ctx, Z15_CTRL, Z15_START_GPU));
    guard.close(guard.ctx);
    CHECK(!z15_dualhp_interrupted() && !guarded.aperture_reads && !guarded.raw_closed);
    hal.close(hal.ctx);
    CHECK(guarded.raw_closed == 1);

    char *args[] = {"tool", "--dual-hp=stripe4k", "--exec-mode", "p20a-tma", "--other", NULL};
    int argc = 5;
    CHECK(!z15_exec_option(&argc, args) && argc == 2 && !strcmp(args[1], "--other"));
    CHECK(!strcmp(getenv("YSYX_DUAL_HP"), "stripe4k") && !strcmp(getenv("YSYX_EXEC_MODE"), "p20a-tma"));
    hal = device(&stopped);
    CHECK(z15_cmdq_select(&hal) == 1 && z15_cmdq_p19(&hal));
    stopped.flags &= ~Z15_CAP_DUAL_HP1;
    CHECK(z15_cmdq_select(&hal) == -1 && !z15_cmdq_p19(&hal));
    puts("C19_DUAL_HP_PASS default, capability, CLI, independent busy guards, reserved bits, CMDQ whitelist, rollover, fault, SIGTERM drain and DMA extent");
    return 0;
}
