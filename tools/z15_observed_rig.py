"""Attach passive counters to the frozen board testbench at each simulated tick."""

import argparse
from pathlib import Path


def substitute(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"frozen rig changed around {old!r}")
    return source.replace(old, new)


def observe(source, gpu_step=2, gpu_divisor=3, *, p17=False, p19a=False, p20a=False):
    if not 0 < gpu_step < gpu_divisor:
        raise ValueError("expected GPU/NPU clock ratio between zero and one")
    result = substitute(source, '#include "Vz15_bd_axi_shell.h"',
                        '#include "Vz15_bd_axi_shell.h"\n#include "Vz15_bd_axi_shell___024root.h"')
    result = substitute(result, "    VerilatedContext context;",
                        "    struct SerialContext : VerilatedContext {\n"
                        "        SerialContext() { threads(1); }\n"
                        "    } context;")
    result = substitute(result, "    unsigned transactions=0;",
                        """    unsigned transactions=0;
    uint64_t c2_dma=0,c2_compute_dma=0,c2_triple=0,c2_gpu_clock=0;
    uint64_t c2_dma_gpu=0,c2_dma_tensor=0,c18_tma_tensor=0;
    uint64_t c3_read_bytes=0,c3_write_bytes=0;
    uint64_t c4_occupancy[8]={};
    uint64_t c4_tc_busy=0,c4_vc_busy=0;
    uint64_t c21b_transfer_overlap=0;
    unsigned last_tensor_action=0;
    uint64_t c4_read_overlap_beats=0,c4_write_overlap_beats=0;""")
    old_step, old_divisor = (3, 4) if p17 else (2, 3)
    result = substitute(result, f"        gpu_phase+={old_step};",
                        f"        const bool was_gpu_high=dut.clk_gpu;\n        gpu_phase+={gpu_step};")
    result = substitute(result, f"if(gpu_phase>={old_divisor}) {{ gpu_phase-={old_divisor};",
                        f"if(gpu_phase>={gpu_divisor}) {{ gpu_phase-={gpu_divisor};")
    result = substitute(result, "        context.timeInc(1);\n        dut.eval();",
                        """        context.timeInc(1);
        dut.eval();
        if(!was_gpu_high && dut.clk_gpu && dut.aresetn &&
           dut.rootp->z15_bd_axi_shell__DOT__implementation__DOT__gpu_busy)
            ++c2_gpu_clock;""")
    read_counter = "ddr_read_bytes+=32; " if p17 else ""
    result = substitute(result, f"            {read_counter}--read_left; ar_st+=32; read_hold=false;",
                        """            c3_read_bytes+=32;
            c4_read_overlap_beats+=dut.rootp->z15_bd_axi_shell__DOT__implementation__DOT__gpu_busy ||
                                   dut.rootp->z15_bd_axi_shell__DOT__implementation__DOT__npu_busy;
            """ + read_counter + "--read_left; ar_st+=32; read_hold=false;")
    result = substitute(result, "            require(write_left!=0,\"W with no AW\");",
                        """            require(write_left!=0,"W with no AW");
            c4_write_overlap_beats+=dut.rootp->z15_bd_axi_shell__DOT__implementation__DOT__gpu_busy ||
                                    dut.rootp->z15_bd_axi_shell__DOT__implementation__DOT__npu_busy;""")
    result = substitute(result, "                ddr[aw_st+j]=uint8_t(dut.m_axi_wdata[j/4]>>(8*(j%4)));",
                        """                {ddr[aw_st+j]=uint8_t(dut.m_axi_wdata[j/4]>>(8*(j%4)));
                 ++c3_write_bytes;}""")
    if p17:
        original = "    int write(unsigned address,uint32_t value,uint8_t strb=15) {"
        result = substitute(result, original, original + "\n"
                            "        if(address==Z15_CTRL && (value==8 || value==32 || value==64))\n"
                            "            last_tensor_action=value;")
    result = substitute(result, "        ++tick_count;",
                      """        ++tick_count;
        if(dut.aresetn) {
            const auto *r=dut.rootp;
            const bool dma=r->z15_bd_axi_shell__DOT__implementation__DOT__dma_busy;
            const bool gpu=r->z15_bd_axi_shell__DOT__implementation__DOT__gpu_busy;
            const bool npu=r->z15_bd_axi_shell__DOT__implementation__DOT__npu_busy;
            ++c4_occupancy[unsigned(npu) | unsigned(gpu)*2u | unsigned(dma)*4u];
            c4_tc_busy+=npu && last_tensor_action==8;
            c4_vc_busy+=npu && (last_tensor_action==32 || last_tensor_action==64);
            c2_dma+=dma;
            c2_compute_dma+=dma && (gpu || npu);
            c2_dma_gpu+=dma && gpu;
            c2_dma_tensor+=dma && npu;
            c2_triple+=dma && gpu && npu;
        }""")
    if p19a:
        result = substitute(result, "            c2_dma+=dma;",
                            "            const bool tma=r->z15_bd_axi_shell__DOT__implementation__DOT__tma__DOT__state==4;\\n"
                            "            c18_tma_tensor+=tma && npu;\\n"
                            "            c2_dma+=dma || tma;".replace("\\n", "\n"))
    if p20a:
        result = "#define Z15_TEST_TMA\n#define Z15_TEST_HP1\n#define YSYX_OBSERVE_DUAL_HP\n" + result
        result = substitute(result, "    Rig() {", """    Rig() {
        deep_axi=true;
        model_hp0_128=true;
        steady_hp=true;""")
        result = substitute(result, "    unsigned transactions=0;", """    unsigned transactions=0;
    uint64_t dma_sizes[2]={}, dma_counts[2]={};
    unsigned lite_slverr=0, dualhp_writes=0;
    bool previous_dma_pending=false;""")
        result = substitute(result, "        if(dut.aresetn) {",
                            "        sample_engines();\n    }\n\n    void sample_engines() {\n        if(dut.aresetn) {")
        result = substitute(result, "        dut.clk_npu=1; slow_edge(); ++tick_count;",
                            "        dut.clk_npu=1; slow_edge(); ++tick_count;\n        sample_engines();")
        result = substitute(result, "            ++c4_occupancy", """            const bool pending=r->z15_bd_axi_shell__DOT__implementation__DOT__dma_pending;
            if(pending && !previous_dma_pending) {
                const uint32_t bytes=r->z15_bd_axi_shell__DOT__implementation__DOT__config_words[3];
                const bool eligible=bytes>=8192;
                ++dma_counts[eligible];
                dma_sizes[eligible]+=bytes;
            }
            previous_dma_pending=pending;
            ++c4_occupancy""")
        result = substitute(result, "            const bool tma=r->z15_bd_axi_shell__DOT__implementation__DOT__tma__DOT__state==4;",
                            """            const bool tma=r->z15_bd_axi_shell__DOT__implementation__DOT__tma_operation_busy &&
                (r->z15_bd_axi_shell__DOT__implementation__DOT__tma__DOT__state==4 ||
                 r->z15_bd_axi_shell__DOT__implementation__DOT__tma_hp1__DOT__state==4);""")
        # Track the wrapper's command classification, including internal
        # CMDQ writes that never cross the test harness's AXI-Lite write helper.
        result = substitute(result, "            c4_tc_busy+=npu && last_tensor_action==8;",
                            """            const unsigned pending_npu=r->z15_bd_axi_shell__DOT__implementation__DOT__npu_pending;
            if (pending_npu)
                last_tensor_action=pending_npu==1 ? 8 : pending_npu==2 ? 32 : 64;
            c4_tc_busy+=npu && last_tensor_action==8;""")
        result = substitute(result, "            c2_dma+=dma || tma;",
                            "            c2_dma+=dma || tma;\n            c21b_transfer_overlap+=npu && (dma || tma);")
        result = substitute(result, "        dut.s_axi_awaddr=address;",
                            "        dualhp_writes+=address==0x1b0;\n        dut.s_axi_awaddr=address;")
        result = substitute(result, "if(sample.b) {dut.s_axi_bready=0; return sample.bresp;}",
                            "if(sample.b) {dut.s_axi_bready=0; lite_slverr+=sample.bresp==2; return sample.bresp;}")
        result = substitute(result, '                require(sample.rresp==0,"AXI-Lite R error");',
                            '                lite_slverr+=sample.rresp==2;\n                require(sample.rresp==0,"AXI-Lite R error");')
    return result


def c22_timing(source):
    source = substitute(source, "    unsigned transactions=0;",
                        "    unsigned transactions=0;\n    uint32_t c22_mark=0;\n"
                        "    uint64_t p22_dma_busy=0,p22_dma_compute=0;")
    return substitute(source, "            const bool dma=r->", """            const bool mover=r->z15_bd_axi_shell__DOT__implementation__DOT__dma_busy ||
                r->z15_bd_axi_shell__DOT__implementation__DOT__tma_operation_busy ||
                r->z15_bd_axi_shell__DOT__implementation__DOT__tri_busy;
            p22_dma_busy+=mover;
            p22_dma_compute+=mover && (r->z15_bd_axi_shell__DOT__implementation__DOT__npu_busy ||
                                      r->z15_bd_axi_shell__DOT__implementation__DOT__gpu_busy);
            const uint32_t marker=r->z15_bd_axi_shell__DOT__implementation__DOT__scratch;
            if (marker != c22_mark && (marker & 0xffff0000u) == 0xc22b0000u)
                std::fprintf(stderr, "C22_MARK stage=%u tick=%llu hp3_read=%llu hp3_write=%llu gpu=%llu "
                                     "tc=%llu vc=%llu dma_busy=%llu overlap=%llu bus_bytes=%llu\\n",
                             marker & 0xffffu, (unsigned long long)tick_count,
                             (unsigned long long)hp3_read_bytes, (unsigned long long)hp3_write_bytes,
                             (unsigned long long)c2_gpu_clock, (unsigned long long)c4_tc_busy,
                             (unsigned long long)c4_vc_busy, (unsigned long long)p22_dma_busy,
                             (unsigned long long)p22_dma_compute,
                             (unsigned long long)(ddr_read_bytes + ddr_write_bytes));
            c22_mark=marker;
            const bool dma=r->""")


def paged_ddr(source):
    """Preserve zero-filled DDR bytes and the BFM's AXI timing, without byte maps."""
    return substitute(source, "    std::map<uint32_t,uint8_t> ddr;",
                      """    struct PagedDdr {
        static constexpr unsigned page_size = 4096;
        using Page = std::array<uint8_t, page_size>;
        std::vector<std::unique_ptr<Page>> pages =
            std::vector<std::unique_ptr<Page>>(Z15_POOL_SIZE / page_size);

        uint8_t &operator[](uint32_t address) {
            require(address >= Z15_POOL_BASE && address - Z15_POOL_BASE < Z15_POOL_SIZE,
                    "DDR BFM address outside aperture");
            const unsigned local = address - Z15_POOL_BASE;
            auto &page = pages[local / page_size];
            if (!page) page = std::make_unique<Page>();
            return (*page)[local % page_size];
        }
    } ddr;""")

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("src", type=Path)
    cli.add_argument("dst", type=Path)
    cli.add_argument("--gpu-clock-ratio", choices=("2:3", "4:5", "24840:32911", "3:4", "161:221"), default="2:3")
    cli.add_argument("--paged-ddr", action="store_true")
    cli.add_argument("--p17", action="store_true", help="instrument the pinned Phase 17 board rig")
    cli.add_argument("--p19a", action="store_true", help="count TMA TRANSFER cycles concurrent with TC")
    cli.add_argument("--p20a", action="store_true", help="sample both frozen Phase 20A ports")
    cli.add_argument("--p22-timing", action="store_true", help="record C22 queue scratch markers")
    args = cli.parse_args()
    step, divisor = map(int, args.gpu_clock_ratio.split(":"))
    instrumented = observe(args.src.read_text(encoding="utf-8"), step, divisor, p17=args.p17 or args.p20a,
                           p19a=args.p19a or args.p20a, p20a=args.p20a)
    if args.paged_ddr:
        instrumented = "#include <array>\n#include <memory>\n#include <vector>\n" + paged_ddr(instrumented)
    if args.p22_timing:
        instrumented = "#define Z15_TEST_HP3\n" + c22_timing(instrumented)
    args.dst.write_text(instrumented, encoding="utf-8")
