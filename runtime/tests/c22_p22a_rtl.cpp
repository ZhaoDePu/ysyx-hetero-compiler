#define Z15_REUSE_P21A_BOARD
#ifdef C22_RTL_P22B
#define Z15_TEST_HP3
#endif
#include "fpga/z15_phase21a/sim/phase21a_board.cpp"

extern "C" {
#include "z15_p22.h"
}

#include <memory>

namespace {
constexpr unsigned data_ddr = 0x10000, final_ddr = 0x300000;
constexpr unsigned pool_queue = 0x1fcc1000, guarded_end = Z15_POOL_SIZE - CMDQ_POOL_TAIL_GUARD;

struct Runtime {
    Rig rig;
    ysyx_hal_t hal{};
    std::unique_ptr<z15_cmdq_plan, decltype(&z15_cmdq_destroy)> plan{z15_cmdq_create(), z15_cmdq_destroy};
    unsigned caps;
    explicit Runtime(bool linked, bool need_q8 = false) {
        rig.deep_axi = true;
        rig.model_hp0_128 = true;
        hal.ctx = &rig;
        hal.mmio_read32 = [](void *p, uint32_t reg, uint32_t *v) { *v = Rig::rd(p, reg); return 0; };
        hal.mmio_write32 = Rig::wr;
        hal.ddr_write = [](void *p, uint32_t addr, const void *bytes, size_t n) {
            Rig::put(p, addr, static_cast<const uint8_t *>(bytes), n);
            return 0;
        };
        hal.cache_sync = [](void *, uint32_t, size_t, int) { return 0; };
        hal.observe = [](void *, ysyx_observation_t *) {};
        caps = rig.read(Z15_CAP_FLAGS);
        require((caps == 0xfff || caps == 0x1fff || caps == 0x7fff) && rig.read(Z15_VERSION) == 0x0c0c0100,
                "Phase 22A capabilities and legacy base ABI");
        require(!need_q8 || (caps & Z15_CAP_P22_Q8), "Q8 test capability");
        require(plan != nullptr, "allocate C22 plan");
        if (linked)
            require(!z15_cmdq_allow_p22_link(plan.get(), caps), "enable true LINK");
    }

    void add(z15_cmdq_op op, unsigned reg = 0, unsigned value = 0) {
        require(!z15_cmdq_add(plan.get(), op, reg, value), "compile queue word");
    }

    void dma(unsigned ddr, unsigned local, unsigned bytes, unsigned store) {
        require(bytes && !(bytes & 31u), "DMA alignment");
        add(CMDQ_ZERO, Z15_STATUS, Z15_DMA_BUSY);
        add(CMDQ_WRITE, Z15_DMA_OFFSET, ddr);
        add(CMDQ_WRITE, Z15_DMA_SCRATCH, local);
        add(CMDQ_WRITE, Z15_DMA_BYTES, bytes);
        add(CMDQ_WRITE, Z15_DMA_FLAGS, store | 2);
        add(CMDQ_WRITE, Z15_CTRL, Z15_START_DMA);
        add(CMDQ_ONE, Z15_STATUS, Z15_DMA_DONE);
    }

    z15_cmdq_stats run(unsigned low, unsigned high, unsigned batches, unsigned count_hint = 0) {
        require(!z15_cmdq_place_bounded(plan.get(), low, high), "place bounded FPGA plan");
        require(z15_cmdq_batches(plan.get()) == batches, "segment count");
        if (count_hint)
            require(z15_cmdq_count(plan.get()) == count_hint, "planned retired count");
        z15_cmdq_stats s;
        const int rc = z15_cmdq_run(plan.get(), &hal, &s);
        if (rc)
            z15_cmdq_report(stderr, &s);
        require(!rc, "run C99 plan on actual RTL");
        require(s.starts == 1 && s.commands == z15_cmdq_count(plan.get()), "one START retires all commands");
        require(!rig.read(Z15_ERROR), "accelerators clean");
        return s;
    }
};

std::vector<uint8_t> bytes_from(const char *path) {
    std::ifstream file(path, std::ios::binary);
    require(file.good(), "read P22V input");
    return {std::istreambuf_iterator<char>(file), {}};
}

void linked_words() {
    Runtime rt(true);
    constexpr unsigned expected = 262144 + 58834;
    for (unsigned i = 0; i < expected - 4; ++i)
        rt.add(CMDQ_NOP);
    rt.add(CMDQ_WRITE, Z15_SCRATCH, 0x22330835);
    const auto s = rt.run(pool_queue, guarded_end, 2, expected);
    require(rt.rig.read(Z15_SCRATCH) == 0x22330835, "tail segment ran");
    z15_cmdq_stats cached;
    z15_cmdq_discard_uploaded_bytes(rt.plan.get());
    const int rc = z15_cmdq_run(rt.plan.get(), &rt.hal, &cached);
    require(!rc && cached.starts == 1 && cached.completed == expected && !cached.upload_bytes, "resident LINK replay");
    printf("C22_LINK PASS segments=262144+58834 retired=%u starts=%llu cycles=%llu upload=%llu replay_upload=%llu pool_end=%u\n",
           s.completed, static_cast<unsigned long long>(s.starts), static_cast<unsigned long long>(s.cycles),
           static_cast<unsigned long long>(s.upload_bytes), static_cast<unsigned long long>(cached.upload_bytes), s.ddr_end);
}

void q8(const std::vector<uint8_t>& input, const std::vector<uint8_t>& gold) {
    const unsigned op = word(input.data()+4), n = word(input.data()+8);
    require((op == 2 || op == 3) && input.size() == 16 + 8 * n && gold.size() == 5 * n + n / 16,
            "Q8 vector geometry");
    Runtime rt(false, true);
    constexpr unsigned xs = 0x10000, ys = 0x20000, a8 = 0x30000, scale_out = 0x40000;
    Rig::put(&rt.rig, data_ddr, input.data()+16, n * 8);
    rt.dma(data_ddr, xs, n*4, 0);
    rt.dma(data_ddr + n*4, ys, n*4, 0);
    require(!z15_p22_q8(rt.plan.get(), rt.caps, op == 2 ? Z15_P22_RMS : Z15_P22_SWIGLU, n,
                        xs, ys, a8, scale_out), "Op15 encoding");
    rt.dma(final_ddr, a8, n, 1);
    rt.dma(final_ddr + n, scale_out, (n/16 + 31u)&~31u, 1);
    const auto s = rt.run(0x600000, 0x710000, 1);
    std::vector<uint8_t> output(n+n/16);
    Rig::get(&rt.rig, final_ddr, output.data(), output.size());
    equal(output, {gold.begin() + n * 4, gold.end()}, "Op15 packed output");
    printf("C22_Q8 PASS op=%u n=%u bytes=%zu retired=%u cycles=%llu\n", op,n,output.size(),
           s.completed,static_cast<unsigned long long>(s.cycles));
}

void top(const std::vector<uint8_t>& input, const std::vector<uint8_t>& gold, unsigned format) {
    require(input.size() == 16 + 4 * Z15_P22_VOCAB && word(input.data()+8) == Z15_P22_VOCAB &&
            gold.size() == 20, "Top1 input shape");
    Runtime rt(true);
    constexpr unsigned dot = 0x0400, wscale = 0x0800, ascale = 0x0c00, out = 0x0d00, bias = 0x10000;
    std::vector<uint8_t> initial(32, 0xa5), clear(2048, 0);
    Rig::put(&rt.rig, data_ddr, clear.data(), clear.size());
    Rig::put(&rt.rig, data_ddr + 2048, initial.data(), 32);
    Rig::put(&rt.rig, data_ddr + 2080, input.data()+16, input.size()-16);
    rt.dma(data_ddr, dot, 2048, 0);
    rt.dma(data_ddr + 2048, out, 32, 0);
    rt.dma(data_ddr + 2080, bias, 4 * Z15_P22_VOCAB, 0);
    z15_p22_rank rank;
    require(!z15_p22_rank_init(&rank, format, format == 1 ? word(input.data()+12) : 0), "rank format");
    for (unsigned i = 0; i < Z15_P22_VOCAB; i += 256) {
        if (i == 65536)
            require(!z15_cmdq_next_link_segment(rt.plan.get()), "explicit split across rank");
        const z15_p22_shard shard = {dot, wscale, out, ascale, bias + 4*i,
            std::min(256u, Z15_P22_VOCAB-i), 1, 1024, 1024, 1};
        require(!z15_p22_top1(rt.plan.get(), rt.caps, &rank, i, &shard), "Top1 shard fields");
    }
    rt.dma(final_ddr, out, 32, 1);
    const auto s = rt.run(0x600000, 0x710000, 2);
    require(rt.rig.ddr_write_bytes == 32, "one aligned DDR mailbox write");
    std::vector<uint8_t> output(32);
    Rig::get(&rt.rig, final_ddr, output.data(), output.size());
    if (format == 1)
        std::copy_n(gold.begin(), 4, initial.begin());
    else
        std::copy(gold.begin()+4, gold.end(), initial.begin());
    if (format == 8)
        std::fill(initial.begin()+16, initial.end(), 0);
    equal(output, initial, "Top1 result, tie, mask and padding");
    printf("C22_TOP PASS n=%u format=%u starts=1 retired=%u DDR_write=32 cycles=%llu\n",
           Z15_P22_VOCAB,format,s.completed,static_cast<unsigned long long>(s.cycles));
}
#ifdef C22_RTL_P22B
#include "c22_p22b_rtl.inc"
#endif

}

int main(int argc, char **argv)
{
    Verilated::commandArgs(argc, argv);
    try {
        if (argc == 2 && std::string(argv[1]) == "link")
            linked_words();
#ifdef C22_RTL_P22B
        else if (argc == 2 && std::string(argv[1]) == "tri")
            tri();
        else if (argc == 4 && (std::string(argv[1]) == "gqa" || std::string(argv[1]) == "gqa-resident"))
            gqa(bytes_from(argv[2]), bytes_from(argv[3]), std::string(argv[1]) == "gqa-resident");
        else if (argc == 7 && std::string(argv[1]) == "rope")
            rope_kv(bytes_from(argv[2]), bytes_from(argv[3]), bytes_from(argv[4]),
                    bytes_from(argv[5]), std::stoul(argv[6]) != 0);
#endif
        else {
            require(argc == 4 || argc == 5, "usage: c22-rtl link | q8 IN OUT | top IN OUT WORDS");
            const auto input = bytes_from(argv[2]), expected = bytes_from(argv[3]);
            require(input.size() >= 16 && word(input.data()) == 0x56323250u, "P22V input magic");
            if (argc == 5 && std::string(argv[1]) == "top")
                top(input, expected, std::stoul(argv[4]));
            else if (argc == 4 && std::string(argv[1]) == "q8")
                q8(input, expected);
            else
                throw std::runtime_error("unknown RTL replay mode");
        }
    } catch (const std::exception &e) {
        fprintf(stderr, "C22_RTL FAIL %s\n", e.what());
        return 1;
    }
    return 0;
}
