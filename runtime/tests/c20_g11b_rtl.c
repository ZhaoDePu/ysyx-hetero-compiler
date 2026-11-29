#include "gpu/c20_g11b_layout.h"
#include "gpu/c20_g11b_words.h"
#include "ysyx_rt.h"
#include "z15_regs.h"
#include "z15_cmdq.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { DDR = 0x10000 };
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "C20 fixture failed: %s\n", #x); goto done; } } while (0)

static int read_reg(const ysyx_hal_t *h, unsigned reg, uint32_t *v)
{
    return h->mmio_read32(h->ctx, reg, v);
}

static int write_reg(const ysyx_hal_t *h, unsigned reg, uint32_t v)
{
    return h->mmio_write32(h->ctx, reg, v);
}

static int ready(const ysyx_hal_t *h, unsigned wait, unsigned busy)
{
    uint32_t status = 0, err = 0, slots = 0;
    for (unsigned i = 0; i < 1600000; ++i) {
        if (read_reg(h, Z15_STATUS, &status) || (status & Z15_HAS_ERROR))
            break;
        if ((status & wait) && !(status & busy))
            return 0;
    }
    read_reg(h, Z15_GPU_SLOTS, &slots);
    read_reg(h, Z15_ERROR, &err);
    fprintf(stderr, "C20 wait failed status=0x%x error=0x%x slots=0x%x\n", status, err, slots);
    return -1;
}

static int move(const ysyx_hal_t *h, unsigned sram, void *bytes, unsigned n, int store)
{
    if (!store && h->ddr_write(h->ctx, DDR, bytes, n))
        return -1;
    if (write_reg(h, Z15_DMA_BASE, Z15_POOL_BASE) || write_reg(h, Z15_DMA_OFFSET, DDR) ||
        write_reg(h, Z15_DMA_SCRATCH, sram) || write_reg(h, Z15_DMA_BYTES, n) ||
        write_reg(h, Z15_DMA_FLAGS, 2u | (unsigned)store) ||
        write_reg(h, Z15_CTRL, Z15_START_DMA) || ready(h, Z15_DMA_DONE, Z15_DMA_BUSY))
        return -1;
    return store ? h->ddr_read(h->ctx, DDR, bytes, n) : 0;
}

static int launch(const ysyx_hal_t *h, unsigned pc, unsigned lanes, const uint32_t *words, size_t bytes)
{
    for (size_t i = 0; i < bytes / 4; ++i)
        if (write_reg(h, Z15_PROGRAM + pc + 4u * (unsigned)i, words[i]))
            return -1;
    return write_reg(h, Z15_GPU_PC, pc) || write_reg(h, Z15_GPU_JOB, lanes << 16) ||
           write_reg(h, Z15_CTRL, Z15_START_GPU) || ready(h, Z15_GPU_DONE, Z15_GPU_BUSY);
}

static uint32_t root(uint64_t n)
{
    uint32_t lo = 0, hi = 1u << 28;
    while (hi - lo > 1) {
        const uint32_t mid = lo + (hi - lo) / 2;
        if ((uint64_t)mid * mid <= n)
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

static int32_t round_away(int64_t v, uint32_t divisor)
{
    return (int32_t)(v < 0 ? -((-v + divisor / 2u) / divisor) : (v + divisor / 2u) / divisor);
}

static int softmax_cases(const ysyx_hal_t *h)
{
    enum { COUNT = 17, STRIDE = 32 };
    uint32_t lut[4104] = {0};
    for (unsigned i = 0; i <= 4096; ++i)
        lut[i] = (uint32_t)lround((1u << 24) * exp(-(double)i / 256.0));
    if (move(h, C20_LUT, lut, sizeof(lut), 0))
        return -1;
    for (unsigned fast = 0; fast < 2; ++fast) {
        uint32_t shape[8] = {COUNT, fast};
        int32_t scores[C20_HEADS][STRIDE] = {{0}}, got[C20_HEADS][STRIDE];
        uint64_t totals[16];
        const int32_t deltas[4] = {0, -262144, -262145, -524288};
        const uint32_t sf[4] = {UINT32_C(1) << 24, 1200u << 8, 0, 0};
        for (unsigned head = 0; head < C20_HEADS; ++head)
            for (unsigned i = 0; i < COUNT; ++i)
                scores[head][i] = (int32_t)(head * 73) + deltas[(i + head) % 4];

        if (move(h, C20_HEADER, shape, sizeof(shape), 0) ||
            move(h, C20_TILE, scores, sizeof(scores), 0) ||
            launch(h, C20_SOFTMAX_PC, 16, c20_softmax_words, sizeof(c20_softmax_words)) ||
            move(h, C20_TILE, got, sizeof(got), 1) ||
            move(h, C20_SOFT_META, totals, sizeof(totals), 1))
            return -1;
        uint32_t sfu_error = 0;
        for (unsigned head = 0; head < C20_HEADS; ++head) {
            uint64_t sum = 0;
            for (unsigned i = 0; i < COUNT; ++i) {
                const unsigned pick = (i + head) % 4;
                const unsigned dx = (unsigned)-deltas[pick];
                const unsigned f = dx & 255u, j = dx >> 8;
                const uint32_t exact = (uint32_t)(((uint64_t)lut[j] * (256u - f) +
                                                  (uint64_t)lut[j + 1] * f + 128u) >> 8);
                const uint32_t want = fast ? sf[pick] : exact;
                if ((uint32_t)got[head][i] != want)
                    return -1;
                const uint32_t err = want > exact ? want - exact : exact - want;
                if (err > sfu_error)
                    sfu_error = err;
                sum += want;
            }
            if (totals[head] != sum)
                return -1;
        }
        printf("C20_SOFTMAX_PASS mode=%s logits=%u max_delta_from_test_lut=%u\n",
               fast ? "EXP" : "Q24", C20_HEADS * COUNT, sfu_error);
    }
    return 0;
}

static int top_cases(const ysyx_hal_t *h)
{
    int32_t a[64], rank[8];
    uint32_t shape[8] = {64};
    for (unsigned i = 0; i < 64; ++i)
        a[i] = (i == 7 || i == 15) ? 931 : (int32_t)i - 200;
    if (move(h, C20_HEADER, shape, sizeof(shape), 0) || move(h, C20_TILE, a, sizeof(a), 0) ||
        launch(h, C20_TOP_PC, 8, c20_top_words, sizeof(c20_top_words)) ||
        move(h, C20_TOP_RESULT, rank, sizeof(rank), 1) ||
        rank[0] != 931 || rank[1] != 7 || rank[2] != 931 || rank[3] != 7)
        return -1;
    shape[1] = C20_STOP0 - 16;
    a[C20_STOP0 - shape[1]] = 2048;
    a[C20_STOP1 - shape[1]] = 1200;
    a[12] = 1300;
    if (move(h, C20_HEADER, shape, sizeof(shape), 0) || move(h, C20_TILE, a, sizeof(a), 0) ||
        launch(h, C20_TOP_PC, 8, c20_top_words, sizeof(c20_top_words)) ||
        move(h, C20_TOP_RESULT, rank, sizeof(rank), 1) ||
        rank[0] != 2048 || rank[1] != C20_STOP0 ||
        rank[2] != 1300 || rank[3] != (int32_t)(shape[1] + 12))
        return -1;
    puts("C20_ARGMAX_PASS signed logits, first-index ties, cross-tile accumulation, stop suppression");
    return 0;
}

int main(void)
{
    ysyx_hal_t hal = {0};
    const char *error = NULL;
    int rc = 1;
    int32_t x[C20_HIDDEN], gamma[C20_HIDDEN], norm[C20_HIDDEN], expected[C20_HIDDEN];
    int8_t quant[C20_HIDDEN];
    uint32_t scale[16];
    uint64_t square = 0;
    for (int i = 0; i < C20_HIDDEN; ++i) {
        x[i] = (i % 147 - 73) * 23871;
        gamma[i] = 65536 + (i % 15 - 7) * 13051;
        square += (int64_t)x[i] * x[i];
    }
    const uint32_t rms = root(square / C20_HIDDEN + 4295);
    for (int i = 0; i < C20_HIDDEN; ++i)
        expected[i] = round_away((int64_t)x[i] * gamma[i], rms);
    CHECK(!ysyx_hal_verilator_open(&hal, &error));
    uint32_t cap;
    CHECK(!read_reg(&hal, Z15_CAP_FLAGS, &cap) && (cap & Z15_CAP_GPU_G11B_WARPCORE));
    CHECK(!move(&hal, C20_NORM_IN, x, sizeof(x), 0));
    CHECK(!move(&hal, C20_NORM_GAMMA, gamma, sizeof(gamma), 0));
    CHECK(!launch(&hal, C20_STATS_PC, 8, c20_stats_words, sizeof(c20_stats_words)));
    CHECK(!launch(&hal, C20_NORM_PC, 16, c20_norm_words, sizeof(c20_norm_words)));
    CHECK(!move(&hal, C20_NORM_Q16, norm, sizeof(norm), 1));
    for (unsigned i = 0; i < C20_HIDDEN; ++i)
        if (norm[i] != expected[i]) {
            fprintf(stderr, "norm[%u]=%d expected=%d (root=%u)\n", i, norm[i], expected[i], rms);
            goto done;
        }
    CHECK(!move(&hal, C20_A8, quant, sizeof(quant), 1));
    CHECK(!move(&hal, C20_NORM_SCALE, scale, sizeof(scale), 1));
    for (unsigned base = 0; base < C20_HIDDEN; base += 64) {
        uint32_t peak = 0;
        for (unsigned j = base; j < base + 64; ++j)
            if ((uint32_t)abs(norm[j]) > peak)
                peak = (uint32_t)abs(norm[j]);
        uint32_t s = (peak + 63u) / 127u;
        if (!s)
            s = 1;
        CHECK(scale[base / 64] == s);
        for (unsigned j = base; j < base + 64; ++j) {
            const int32_t q = round_away(norm[j], s);
            if (quant[j] != (q < -127 ? -127 : q > 127 ? 127 : q)) { fprintf(stderr, "A8[%u]=%d expected=%d\n", j, quant[j], q); goto done; }
        }
    }
    puts("C20_RMS_A8_PASS 896 Q16 values, 896 A8 bytes, 14 scales");
    CHECK(!softmax_cases(&hal));
    CHECK(!top_cases(&hal));
    rc = 0;
done:
    if (error)
        fputs(error, stderr);
    if (hal.close)
        hal.close(hal.ctx);
    return rc;
}
