#define _POSIX_C_SOURCE 200809L
#include "z15_cmdq.h"
#include "z15_dualhp.h"
#include "z15_regs.h"

#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { SRC = 0x1fe0, DST = 0x201fe0, ROW = 4096, PAD = 64, DONE = 2 };
typedef struct { uint32_t reg, value; } reg_write;

static int read_reg(const ysyx_hal_t *h, uint32_t reg, uint32_t *value)
{
    return h->mmio_read32(h->ctx, reg, value);
}

static int write_regs(const ysyx_hal_t *h, const reg_write *regs, size_t count)
{
    for (size_t i = 0; i < count; ++i)
        if (h->mmio_write32(h->ctx, regs[i].reg, regs[i].value))
            return -1;
    return 0;
}

static int wall(const ysyx_hal_t *h, uint64_t *value)
{
    for (unsigned attempt = 0; attempt < 8; ++attempt) {
        uint32_t hi, lo, again;
        if (read_reg(h, Z15_WALL_CYCLES + 4, &hi) || read_reg(h, Z15_WALL_CYCLES, &lo) ||
            read_reg(h, Z15_WALL_CYCLES + 4, &again))
            return -1;
        if (hi == again) {
            *value = ((uint64_t)hi << 32) | lo;
            return 0;
        }
    }
    return -1;
}

static int wait_done(const ysyx_hal_t *h, int tma)
{
    const uint32_t reg = tma ? Z15_TMA_STATUS : Z15_STATUS;
    const uint32_t busy = tma ? Z15_TMA_BUSY : Z15_DMA_BUSY;
    const uint32_t complete = tma ? (unsigned)DONE : Z15_DMA_DONE;
    const uint32_t fault = tma ? Z15_TMA_FAULT : Z15_HAS_ERROR;
    struct timespec start, now;
    if (clock_gettime(CLOCK_MONOTONIC, &start))
        return -1;
    for (unsigned tries = 0;; ++tries) {
        uint32_t status, error;
        if (read_reg(h, reg, &status) || (status & fault))
            return -1;
        if (!(status & busy) && (status & complete)) {
            if (tma && (read_reg(h, Z15_TMA_ERR, &error) || error))
                return -1;
            return read_reg(h, Z15_ERROR, &error) || error ? -1 : 0;
        }
        if (!(tries & 255u) &&
            (clock_gettime(CLOCK_MONOTONIC, &now) || now.tv_sec - start.tv_sec > 10))
            return -1;
    }
}

static int transfer(const ysyx_hal_t *h, unsigned offset, unsigned bytes, int tma, int store)
{
    if (tma) {
        const reg_write writes[] = {
            {Z15_TMA_DDR, Z15_POOL_BASE + offset}, {Z15_TMA_SRAM, 0},
            {Z15_TMA_BYTES, ROW}, {Z15_TMA_ROWS, bytes / ROW},
            {Z15_TMA_DDR_STRIDE, ROW + PAD}, {Z15_TMA_SRAM_STRIDE, ROW},
            {Z15_TMA_CTRL, Z15_TMA_START | (store ? Z15_TMA_STORE : 0u)}
        };
        return write_regs(h, writes, sizeof(writes) / sizeof(writes[0])) || wait_done(h, 1);
    }
    const reg_write writes[] = {
        {Z15_DMA_BASE, Z15_POOL_BASE}, {Z15_DMA_OFFSET, offset},
        {Z15_DMA_SCRATCH, 0}, {Z15_DMA_BYTES, bytes},
        {Z15_DMA_FLAGS, 2u | (unsigned)store}, {Z15_CTRL, Z15_START_DMA}
    };
    return write_regs(h, writes, sizeof(writes) / sizeof(writes[0])) || wait_done(h, 0);
}

static int compare(ysyx_hal_t *h, unsigned bytes, int tma, double mhz, uint64_t *single)
{
    const unsigned row = tma ? ROW : bytes;
    const unsigned stride = row + (tma ? PAD : 0);
    const unsigned span = stride * (bytes / row);
    uint8_t *buffers = malloc(3u * span);
    if (!buffers)
        return -1;
    uint8_t *seed = buffers, *want = seed + span, *readback = want + span;
    for (unsigned i = 0; i < span; ++i) {
        seed[i] = (uint8_t)(97u * i + (i / 32u) * 43u + (i / 4096u) * 13u);
        want[i] = i % stride < row ? seed[i] : 0xa5u;
    }
    memset(readback, 0xa5, span);
    z15_hp1_stats before, after;
    uint64_t start, mid, end;
    int rc = h->ddr_write(h->ctx, SRC, seed, span) || h->ddr_write(h->ctx, DST, readback, span) ||
             h->cache_sync(h->ctx, SRC, span, 1) || h->cache_sync(h->ctx, DST, span, 1) ||
             z15_dualhp_stats(h, &before) || wall(h, &start) ||
             transfer(h, SRC, bytes, tma, 0) || wall(h, &mid) ||
             transfer(h, DST, bytes, tma, 1) || wall(h, &end) || z15_dualhp_stats(h, &after) ||
             h->cache_sync(h->ctx, DST, span, 0) || h->ddr_read(h->ctx, DST, readback, span) ||
             memcmp(want, readback, span);
    if (!rc) {
        const uint32_t reads = after.reads - before.reads;
        const uint32_t writes = after.writes - before.writes;
        const int route = after.mode && (tma || bytes >= Z15_DUAL_HP_MIN_BYTES);
        rc = (route ? !reads || !writes : reads || writes) || mid <= start || end <= mid;
        if (!rc) {
            if (!after.mode)
                *single = end - start;
            printf("%s,%u,%" PRIu32 ",%" PRIu64 ",%" PRIu64 ",%.6f,%.6f,%.6f,"
                   "%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu64 ",PASS\n",
                   tma ? "tma2d" : "dma1d", bytes, after.mode, mid - start, end - mid,
                   mhz * bytes / (1000.0 * (mid - start)), mhz * bytes / (1000.0 * (end - mid)),
                   (double)*single / (end - start), reads, writes, after.errors,
                   ((uint64_t)reads + writes) * 32u);
        }
    }
    if (rc)
        fprintf(stderr, "C19_BENCH_FAIL bytes=%u transfer=%s\n", bytes, tma ? "tma2d" : "dma1d");
    free(buffers);
    return rc;
}

int main(int argc, char **argv)
{
    int sim = 0;
    double mhz = 200;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--backend") && i + 1 < argc) {
            const char *mode = argv[++i];
            if (strcmp(mode, "linux") && strcmp(mode, "verilator"))
                goto usage;
            sim = !strcmp(mode, "verilator");
        } else if (!strcmp(argv[i], "--npu-mhz") && i + 1 < argc) {
            char *end;
            mhz = strtod(argv[++i], &end);
            if (*end || !(mhz >= 1 && mhz <= 1000))
                goto usage;
        } else {
            goto usage;
        }
    }
    if (unsetenv("YSYX_DUAL_HP"))
        return 1;
    ysyx_hal_t hal;
    const char *error = NULL;
    int status = -1;
#ifdef YSYX_WITH_VERILATOR
    if (sim)
        status = ysyx_hal_verilator_open(&hal, &error);
    else
#endif
    if (!sim)
        status = ysyx_hal_linux_open(&hal, NULL, NULL, &error);
    if (status) {
        fprintf(stderr, "%s\n", error ? error : "Requested benchmark backend is unavailable");
        return 1;
    }
    status = z15_dualhp_bench_attach(&hal, &error);
    if (status)
        fprintf(stderr, "%s\n", error ? error : "Could not take dual-HP control");
    const unsigned sizes[] = {8160, 8192, 65536, 131072, 262144, 524288, 1048576};
    const unsigned modes[] = {0, 1, 3};
    uint64_t baseline[sizeof(sizes) / sizeof(sizes[0])][2] = {{0}};
    if (!status)
        puts("transfer,bytes_each_way,mode,read_cycles,write_cycles,read_gbs,write_gbs,speedup,"
             "hp1_read_beats,hp1_write_beats,hp1_errors,hp1_bytes,golden");
    for (size_t m = 0; !status && m < sizeof(modes) / sizeof(modes[0]); ++m) {
        status = z15_dualhp_set(&hal, modes[m]);
        for (size_t i = 0; !status && i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
            status = compare(&hal, sizes[i], 0, mhz, &baseline[i][0]);
            if (!status && i >= 2)
                status = compare(&hal, sizes[i], 1, mhz, &baseline[i][1]);
        }
    }
    const int cleanup = z15_dualhp_finish(&hal);
    hal.close(hal.ctx);
    return status || cleanup ? 1 : 0;

usage:
    fputs("Usage: z15_dualhp_bench [--backend linux|verilator] [--npu-mhz 200]\n", stderr);
    return 2;
}
