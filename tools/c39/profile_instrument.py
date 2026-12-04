"""Add read-only VC probes to the shared frozen-Tile simulation fixture."""
from pathlib import Path
import sys

def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(old)
    return text.replace(old, new)

source, out = (Path(x) for x in sys.argv[1:])
sv = replace((source / "tile_tb.sv").read_text(), "  output wire [2:0] bench_cpu_kind",
    """  output wire [2:0] c39_state,
  output wire c39_io_wait,
  output wire [2:0] bench_cpu_kind""")
sv = sv.replace("  assign bench_push=", """  assign c39_state=dut.vc.legacy.vc.state;
  assign c39_io_wait=dut.vc.legacy.vc.io_valid && !dut.vc.legacy.vc.io_ready;
  assign bench_push=""")
cpp = (source / "model_rtl.cpp").read_text()
cpp = replace(cpp, "    std::array<Profile,25> phases{};", """    std::array<Profile,25> phases{};
    const bool instruction_profile=std::getenv("C39_VC_TRACE")!=nullptr;
    struct VcCounter { uint64_t by_state[8]{}, mem_stall=0; };
    std::vector<VcCounter> vc_insn(1024*512);""")
cpp = replace(cpp, "            if(vc_busy) ++p.vc[vc_tag];", """            if(vc_busy) ++p.vc[vc_tag];
            if(instruction_profile && vc_busy && vc_tag<1024) {
                auto &entry=vc_insn[vc_tag*512+t.bench_vc_pc];
                ++entry.by_state[t.c39_state];
                entry.mem_stall+=t.c39_io_wait;
            }""")
cpp = replace(cpp, '            std::cout<<"{\\\\"event\\\\":\\\\""'.replace("\\\\","\\"), '''            if(instruction_profile) for(unsigned i=0;i<vc_insn.size();++i) {
                const auto &e=vc_insn[i];
                if(!std::any_of(std::begin(e.by_state),std::end(e.by_state),[](uint64_t n){return n!=0;})) continue;
                std::cout<<"{\\"event\\":\\"micro\\",\\"entry\\":"<<(i/512)<<",\\"pc\\":"<<(i%512)
                         <<",\\"mem_stall\\":"<<e.mem_stall<<",\\"states\\":[";
                for(unsigned j=0;j<8;++j) std::cout<<(j?",":"")<<e.by_state[j];
                std::cout<<"]}\\n";
            }
            std::cout<<"{\\"event\\":\\""
'''.rstrip("\n"))
(out / "tile_tb.sv").write_text(sv)
(out / "model_rtl.cpp").write_text(cpp)
