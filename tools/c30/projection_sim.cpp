#include "Vprojection_tb.h"
#include "verilated.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
uint64_t npc_trace_instructions = 0;
int npc_last_pc = 0, npc_last_exception = -1;
std::array<unsigned,16> recent_npc_pc{};
}

extern "C" void npc_ebreak(int, int, int) {}
extern "C" void npc_trace_inst(int pc, int) { recent_npc_pc[npc_trace_instructions++ & 15] = unsigned(pc); npc_last_pc = pc; }
extern "C" void npc_trace_exception(int cause) { npc_last_exception = cause; }

namespace {
constexpr uint64_t base = 0x800000000ull;
constexpr uint64_t default_result_offset = 0x1000000;
constexpr uint64_t ddr_size = 0x18000000;
constexpr unsigned line = 64;

using Bytes = std::vector<uint8_t>;
Bytes load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    return Bytes(std::istreambuf_iterator<char>(in), {});
}
void save(const std::string& path, const Bytes& b) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(b.data()), b.size());
    if (!out) throw std::runtime_error("cannot write " + path);
}
uint32_t packed(const uint8_t* p) {
    return uint32_t(p[0]) | uint32_t(p[1])<<8 | uint32_t(p[2])<<16 | uint32_t(p[3])<<24;
}
struct Burst {
    uint64_t offset=0, ready=0;
    unsigned n=0;
};
unsigned checked_span(uint64_t addr, unsigned n) {
    if (addr < base || addr-base + line*n > ddr_size || addr%line
           || (addr%4096)+line*n>4096 || n<1 || n>16)
        throw std::runtime_error("invalid DDR burst");
    return unsigned(addr-base);
}
void tick(Vprojection_tb& t) {
    t.clk=1;t.eval();
    t.clk=0;t.eval();
}
}

int main(int argc,char** argv) try {
    if (argc != 6 && argc != 13 && argc != 14)
        throw std::runtime_error("case out latency serialize tcm=fw|put [LD0 LD1 ST TC VC SC NET [output_offset]]");
    // Match the FPGA synthesis setting for an architectural EBREAK.
    std::vector<const char*> verilator_args(argv,argv+argc);
    verilator_args.push_back("+npc-ebreak-trap");
    Verilated::commandArgs(int(verilator_args.size()),verilator_args.data());
    const std::string dir=argv[1], out=argv[2];
    const unsigned latency = std::stoul(argv[3]);
    const bool capture_mismatch = std::getenv("VALENCE_TEST_CAPTURE_MISMATCH")!=nullptr;
    const bool inject_final_b = std::getenv("VALENCE_TEST_FAIL_LAST_B")!=nullptr;
    const bool serial=std::stoul(argv[4])!=0, fw=std::string(argv[5])=="fw";
    const auto code=load(dir+"/npc.bin"), before=load(dir+"/ddr_init.bin"), golden=load(dir+"/ddr_expected.bin");
    const auto mailbox=load(dir+"/mailbox_expected.bin"), vc=load(dir+"/vc.bin");
    const bool has_sc=std::ifstream(dir+"/sc.bin",std::ios::binary).good();
    const auto sc=has_sc ? load(dir+"/sc.bin") : Bytes{};
    if (has_sc && (sc.empty() || sc.size()>2048 || sc.size()%4))
        throw std::runtime_error("invalid SC microcode size");
    const uint64_t result_offset=argc==14 ? std::stoull(argv[13],nullptr,0) : default_result_offset;
    if (golden.empty() || golden.size()%line || mailbox.size()%4
        || (argc==6 && (golden.size()%128 || mailbox.size()!=golden.size()/32))
        || code.empty() || code.size()%64 || code.size()>16384 || before.size()>result_offset
        || result_offset%64 || result_offset>ddr_size || golden.size()>ddr_size-result_offset
        || vc.empty() || vc.size()>2048 || vc.size()%4)
        throw std::runtime_error("invalid case geometry");
    const unsigned tc_count=mailbox.size()/4;
    std::array<unsigned,7> expected_pushes{1+(tc_count+1)/2,tc_count/2,1,tc_count,0,0,0};
    if (argc>=13)
        for (unsigned i=0;i<expected_pushes.size();++i)
            expected_pushes[i]=std::stoul(argv[6+i],nullptr,0);
    if (expected_pushes[3]!=tc_count)
        throw std::runtime_error("TC job count must equal number of golden windows");
    Bytes memory(result_offset+golden.size(),0);
    std::copy(before.begin(),before.end(),memory.begin());
    Vprojection_tb t;
    t.clk=0;t.rst=1;t.host_serialize=serial;t.host_start=0;
    t.arready=0;t.awready=0;t.wready=0;t.rvalid=0;t.bvalid=0;
    t.rid=0;t.rlast=0;t.bresp=0;t.sc_prog_we=0;t.sc_bench_enable=has_sc || std::getenv("VALENCE_TEST_LONG_JOB")!=nullptr;t.rx_valid=0;t.fw_tcm_we=0;t.vc_cfg_we=0;
    for(int i=0;i<4;++i)tick(t);
    t.rst=0;
    for(int i=0;i<4;++i)tick(t);
    if (fw) {
        for(unsigned i=0;i<code.size()/4;++i) {
            t.fw_tcm_we=1;t.fw_tcm_addr=i;t.fw_tcm_data=packed(code.data()+4*i);tick(t);
        }
        t.fw_tcm_we=0;
    } else {
        for (unsigned at=0;at<code.size();at+=line) {
            t.rx_valid=1;t.rx_addr=at;
            for (unsigned j=0;j<line/4;++j) t.rx_data[j]=packed(code.data()+at+4*j);
            t.eval();
            unsigned delay=0;
            while(!t.rx_ready) {
                if (++delay>100 || t.rx_error) throw std::runtime_error("TCM PUT stall/fault");
                tick(t);
            }
            tick(t);
        }
        t.rx_valid=0;
    }
    if (vc.size()>4 || packed(vc.data())!=0) {
        for (unsigned i=0;i<vc.size()/4;++i) {
            t.vc_cfg_we=1;t.vc_cfg_addr=i;t.vc_cfg_data=packed(vc.data()+4*i);
            t.eval();
            unsigned delay=0;
            while(!t.vc_cfg_ready) {
                if (++delay>100) throw std::runtime_error("VC ucode loading stall");
                tick(t);
            }
            tick(t);
        }
        t.vc_cfg_we=0;
    }
    for(unsigned i=0;i<sc.size()/4;++i) {
        t.sc_prog_we=1;t.sc_prog_addr=i;t.sc_prog_data=packed(sc.data()+4*i);tick(t);
    }
    t.sc_prog_we=0;
    for(int i=0;i<8;++i)tick(t);
    t.host_start=1;
    tick(t);
    t.host_start=0;
    std::array<Burst,32> rq{};
    std::deque<Burst> wq;
    std::deque<uint64_t> bq;
    std::array<unsigned,7> queues{};
    uint64_t rd=0,wr=0,nb=0,ar=0,aw=0,busy=0,panel=0,tcd=0,acks=0,accepted=0;
    uint64_t last_b=0, vc_busy=0, tma_busy=0, vc_tma_overlap=0, tc_tma_overlap=0, npc_active=0, vc_tc_overlap=0;
    int read_in_progress=-1;
    bool failing_b_accepted=false, mailbox_mismatch=false;
    const uint64_t budget = std::getenv("VALENCE_TEST_FULL_HEAD") ? 80000000 : 20000000;
    for (uint64_t cycles=1; cycles<budget; ++cycles) {
        t.arready=1;
        t.awready=wq.size()<32;
        t.wready=!wq.empty();
        t.bvalid=!bq.empty() && bq.front()<=cycles;
        t.bresp=(inject_final_b && t.bvalid && bq.size()==1 && wq.empty() && wr==golden.size()) ? 2 : 0;
        if (read_in_progress<0) {
            // Select a ready ID and rotate priority across IDs; once chosen,
            // hold every payload stable until the DUT consumes it.
            for (unsigned step=0;step<32;++step) {
                unsigned id=(cycles+17*step)%32;
                if (rq[id].n && rq[id].ready<=cycles) {read_in_progress=id;break;}
            }
        }
        t.rvalid=read_in_progress>=0;
        if(t.rvalid) {
            const auto& b=rq[read_in_progress];
            t.rid=read_in_progress;t.rlast=b.n==1;
            for(unsigned j=0;j<line/4;j++)t.rdata[j]=packed(memory.data()+b.offset+4*j);
        }
        t.eval();
        if(t.fault || t.timeout_irq) {
            if(t.fault && !t.timeout_irq && t.irq && !t.active && failing_b_accepted) {
                if (!std::equal(before.begin(),before.end(),memory.begin()))
                    throw std::runtime_error("failed B altered original DDR bytes");
                std::cout << "{\"status\":\"PASS_FAIL_B_REJECTED\",\"cycles\":" << cycles
                          << ",\"last_failed_b_cycle\":" << last_b
                          << ",\"original_ddr_bytes_unchanged\":" << before.size() << "}\n";
                return 0;
            }
            std::cerr << "fault flags=0x" << std::hex << t.bench_fault_flags
                      << " npc_last_pc=0x" << npc_last_pc << std::dec
                      << " npc_exception=" << npc_last_exception
                      << " vc_pc=" << t.bench_vc_pc << " B=" << nb << " Wbytes=" << wr << '\n';
            std::cerr << "recent NPC trace PCs:";
            for (unsigned i=0;i<16;++i) std::cerr << ' ' << std::hex << recent_npc_pc[(npc_trace_instructions+i)&15];
            std::cerr << std::dec << '\n';
            throw std::runtime_error("controller fault at "+std::to_string(cycles));
        }
        if(t.bench_push) {
            if(t.bench_queue>=7)throw std::runtime_error("illegal VQ queue");
            ++queues[t.bench_queue];
        }
        npc_active+=t.bench_npc_live;
        vc_tc_overlap+=t.bench_vc_busy && t.bench_tc_busy;
        vc_busy+=t.bench_vc_busy;
        tma_busy+=t.bench_tma_busy;
        vc_tma_overlap+=t.bench_vc_busy && t.bench_tma_busy;
        tc_tma_overlap+=t.bench_tc_busy && t.bench_tma_busy;
        busy+=t.bench_tc_busy;panel+=t.bench_tc_panel;tcd+=t.bench_tc_done;
        if(t.bench_tc_result){
            if (accepted>=tc_count) throw std::runtime_error("excess mailbox results");
            const auto expected=packed(mailbox.data()+4*accepted);
            if (t.bench_result_epoch!=t.epoch || t.bench_result_word!=expected) {
                std::cerr << "mailbox index=" << accepted << " cycle=" << cycles
                          << " data=0x" << std::hex << t.bench_result_word
                          << " expected=0x" << expected << std::dec
                          << " result_epoch=" << t.bench_result_epoch << " epoch=" << t.epoch << '\n';
                mailbox_mismatch = true;
                if (!capture_mismatch) throw std::runtime_error("mailbox value/epoch mismatch");
            }
            ++accepted;
        }
        if(t.bench_mailbox_ack && ++acks!=t.bench_ack_word)throw std::runtime_error("mailbox ACK order mismatch");
        if(t.irq) {
            if (inject_final_b) throw std::runtime_error("SLVERR did not fault the job");
            if(!last_b || !bq.empty() || !wq.empty() || t.active || cycles<=last_b)
                throw std::runtime_error("IRQ is not after the final B");
            if (tcd!=tc_count || acks!=tc_count || accepted!=tc_count ||
                queues!=expected_pushes || wr!=golden.size())
                throw std::runtime_error("retirement/output cardinality mismatch");
            auto found=Bytes(memory.begin()+result_offset,memory.begin()+result_offset+golden.size());
            save(out,found);
            unsigned different=0;
            for (unsigned i=0;i<golden.size();++i) different += found[i]!=golden[i];
            if (different || mailbox_mismatch)
                throw std::runtime_error("DDR bytes differ: "+std::to_string(different)
                    + (mailbox_mismatch ? "; mailbox mismatch" : ""));
            std::cout << "{\"status\":\"PASS\",\"cycles\":" << cycles
                << ",\"tc_busy_cycles\":" << busy << ",\"tc_issue_cycles\":" << panel
                << ",\"sc_cycles\":" << t.bench_sc_cycles << ",\"vc_busy_cycles\":" << vc_busy << ",\"tma_busy_cycles\":" << tma_busy
                << ",\"vc_tma_overlap_cycles\":" << vc_tma_overlap << ",\"tc_tma_overlap_cycles\":" << tc_tma_overlap
                << ",\"npc_live_cycles\":" << npc_active
                << ",\"npc_trace_instructions\":" << npc_trace_instructions << ",\"vc_tc_overlap_cycles\":" << vc_tc_overlap
                << ",\"tc_jobs\":" << tcd << ",\"mailbox_acks\":" << acks
                << ",\"ar_bursts\":" << ar << ",\"aw_bursts\":" << aw << ",\"b_responses\":" << nb
                << ",\"ddr_read_bytes\":" << rd << ",\"ddr_write_bytes\":" << wr
                << ",\"last_b_cycle\":" << last_b << ",\"golden_bytes\":" << golden.size()
                << ",\"ddr_diff_bytes\":" << different << ",\"starts\":1,\"pushes\":"
                << std::accumulate(queues.begin(),queues.end(),0u)
                << ",\"serialized\":" << (serial?"true":"false")
                << ",\"read_rtt_cycles\":" << latency
                << ",\"tc_busy_fraction\":" << double(busy)/double(cycles)
                << ",\"tc_issue_fraction\":" << double(panel)/double(cycles) << "}\n";
            return 0;
        }
        const bool read=t.rvalid && t.rready, addr=t.arvalid && t.arready;
        const bool wa=t.awvalid && t.awready, write=t.wvalid && t.wready, ret=t.bvalid && t.bready;
        const bool bad_b=ret && t.bresp;
        const auto new_araddr=t.araddr,new_awaddr=t.awaddr;
        const auto rid=t.arid;
        const unsigned new_alen=unsigned(t.arlen)+1,new_wlen=unsigned(t.awlen)+1;
        const bool last=t.wlast;
        const auto strobes=t.wstrb;
        std::array<uint32_t,16> payload{};
        if(write)for(unsigned i=0;i<16;i++)payload[i]=t.wdata[i];
        tick(t);
        if(read) {
            auto& b=rq[read_in_progress];b.offset+=line;--b.n;rd+=line;read_in_progress=-1;
        }
        if(addr) {
            if (checked_span(new_araddr,new_alen)+line*new_alen>memory.size()) throw std::runtime_error("AXI read outside staged aperture");
            if(rq[rid].n) throw std::runtime_error("duplicate in-flight ARID");
            rq[rid]={checked_span(new_araddr,new_alen),cycles+latency,new_alen};++ar;
        }
        if(ret){++nb;last_b=cycles;bq.pop_front();failing_b_accepted|=bad_b;}
        if(write) {
            auto& b=wq.front();
            if(last!=(b.n==1)) throw std::runtime_error("WLAST mismatch");
            if (b.offset<result_offset || b.offset+line>result_offset+golden.size() || strobes!=UINT64_MAX)
                throw std::runtime_error("unexpected write footprint/strobes");
            for(unsigned j=0;j<line;++j)memory[b.offset+j]=uint8_t(payload[j/4]>>(8*(j%4)));
            wr+=line;b.offset+=line;
            if(--b.n==0){wq.pop_front();bq.push_back(cycles+latency);}
        }
        if(wa) {
            const auto start=checked_span(new_awaddr,new_wlen);
            if (start+line*new_wlen>memory.size())
                throw std::runtime_error("AXI write outside staged aperture");
            wq.push_back({start,0,new_wlen});
            ++aw;
        }
    }
    throw std::runtime_error("watchdog limit without IRQ");
} catch(const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
