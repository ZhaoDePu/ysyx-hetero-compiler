#include "ysyx_rt.h"
#include "z15_dualhp.h"

#define main frozen_board_regression_main
#include "observed_rig.inc"
#undef main

namespace {
int read_word(void *opaque, uint32_t address, uint32_t *value)
{
    try {
        *value = static_cast<Rig *>(opaque)->read(address);
        return 0;
    } catch (const std::exception &error) {
        fprintf(stderr, "Verilator read: %s\n", error.what());
        return -1;
    }
}

int write_word(void *opaque, uint32_t address, uint32_t value)
{
    try {
        int response = static_cast<Rig *>(opaque)->write(address, value);
        if (response) {
            const uint32_t error = static_cast<Rig *>(opaque)->read(Z15_ERROR);
            fprintf(stderr, "Verilator write offset=0x%x response=%d fault=0x%x\n",
                    unsigned(address), response, unsigned(error));
        }
        return response ? -1 : 0;
    } catch (const std::exception &error) {
        fprintf(stderr, "Verilator write: %s\n", error.what());
        return -1;
    }
}

int write_ddr(void *opaque, uint32_t offset, const void *data, size_t size)
{
    if (offset > Z15_POOL_SIZE || size > Z15_POOL_SIZE - offset)
        return -1;
    try {
        Rig::put(opaque, offset, static_cast<const uint8_t *>(data), size);
        return 0;
    } catch (const std::exception &error) {
        fprintf(stderr, "Verilator DDR write: %s\n", error.what());
        return -1;
    }
}

int read_ddr(void *opaque, uint32_t offset, void *data, size_t size)
{
    if (offset > Z15_POOL_SIZE || size > Z15_POOL_SIZE - offset)
        return -1;
    try {
        Rig::get(opaque, offset, static_cast<uint8_t *>(data), size);
        return 0;
    } catch (const std::exception &error) {
        fprintf(stderr, "Verilator DDR read: %s\n", error.what());
        return -1;
    }
}

int sync_ddr(void *, uint32_t offset, size_t size, int)
{
    return offset > Z15_POOL_SIZE || size > Z15_POOL_SIZE - offset ? -1 : 0;
}

void observe(void *opaque, ysyx_observation_t *stats)
{
    const Rig &rig = *static_cast<Rig *>(opaque);
    uint64_t transactions = rig.transactions;
#ifdef YSYX_OBSERVE_DUAL_HP
    transactions += rig.hp1_transactions;
#endif
    *stats = {transactions, rig.c2_dma, rig.c2_compute_dma, rig.c2_triple,
              rig.c2_gpu_clock, rig.c2_dma_gpu, rig.c2_dma_tensor};
}

void close_sim(void *opaque)
{
    Rig *rig = static_cast<Rig *>(opaque);
#ifdef YSYX_OBSERVE_DUAL_HP
    fprintf(stderr, "C19_RTL_BUS dma_lt8k_desc=%llu dma_lt8k_bytes=%llu"
                    " dma_ge8k_desc=%llu dma_ge8k_bytes=%llu"
                    " axi_read_bytes=%llu axi_write_bytes=%llu axi_hp1_read_bytes=%llu"
                    " axi_hp1_write_bytes=%llu simultaneous_read=%llu simultaneous_write=%llu"
                    " slverr=%u hp1_errors=%u dualhp_writes=%u final_mode=%u\n",
            (unsigned long long)rig->dma_counts[0], (unsigned long long)rig->dma_sizes[0],
            (unsigned long long)rig->dma_counts[1], (unsigned long long)rig->dma_sizes[1],
            (unsigned long long)rig->ddr_read_bytes, (unsigned long long)rig->ddr_write_bytes,
            (unsigned long long)rig->hp1_read_bytes, (unsigned long long)rig->hp1_write_bytes,
            (unsigned long long)rig->read_overlap, (unsigned long long)rig->write_overlap,
            rig->lite_slverr, unsigned(rig->dut.rootp->z15_bd_axi_shell__DOT__implementation__DOT__hp1_errors),
            rig->dualhp_writes,
            unsigned(rig->dut.rootp->z15_bd_axi_shell__DOT__implementation__DOT__dual_hp_config));
#endif
    rig->dut.final();
    delete rig;
}
}

extern "C" int ysyx_hal_verilator_open(ysyx_hal_t *out, const char **error)
{
    return z15_verilator_open_policy(out, 1, error);
}

extern "C" int z15_verilator_open_policy(ysyx_hal_t *out, int eligible, const char **error)
{
    try {
        auto *rig = new Rig;
        ysyx_hal_t session = {rig, read_word, write_word, write_ddr, read_ddr, sync_ddr, observe, close_sim};
        if (z15_dualhp_attach_policy(&session, 1, eligible, error)) {
            close_sim(rig);
            return -1;
        }
        *out = session;
        return 0;
    } catch (const std::exception &cause) {
        fprintf(stderr, "Verilator setup: %s\n", cause.what());
        if (error)
            *error = "frozen Z15 simulator setup failed";
        return -1;
    }
}

extern "C" uint64_t ysyx_verilator_tma_tensor(const ysyx_hal_t *hal)
{
    return static_cast<const Rig *>(z15_dualhp_raw(hal)->ctx)->c18_tma_tensor;
}

extern "C" void ysyx_verilator_p21b_counters(const ysyx_hal_t *hal, uint64_t values[8])
{
    const auto *rig = static_cast<const Rig *>(z15_dualhp_raw(hal)->ctx);
    values[0] = rig->c4_tc_busy;
    values[1] = rig->c4_vc_busy;
    values[2] = rig->c21b_transfer_overlap;
#ifdef YSYX_OBSERVE_DUAL_HP
    values[3] = rig->ddr_read_bytes + rig->ddr_write_bytes;
    values[4] = rig->hp1_read_bytes + rig->hp1_write_bytes;
    values[5] = rig->read_overlap;
    values[6] = rig->write_overlap;
    values[7] = rig->lite_slverr;
#else
    for (unsigned i = 3; i < 8; ++i)
        values[i] = 0;
#endif
}
