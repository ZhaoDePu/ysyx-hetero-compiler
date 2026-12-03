// Run a 32-thread SC kernel through the frozen G15D exposed job/memory ABI.
#include "Va12_sc4_compat.h"
#include "verilated.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <vector>

namespace {
constexpr uint32_t base=0x1e0000;
constexpr size_t ncols=32;

std::vector<uint8_t> contents(const char *name) {
    std::ifstream f(name,std::ios::binary);
    return {std::istreambuf_iterator<char>(f),std::istreambuf_iterator<char>()};
}

void tick(Va12_sc4_compat &s) {
    s.clk=0; s.eval();
    s.clk=1; s.eval();
}
}

int main(int argc,char **argv) {
    if (argc!=6) return 2;
    const auto code=contents(argv[1]), partials=contents(argv[3]), gold=contents(argv[4]);
    const bool expanding=std::strcmp(argv[2],"expand")==0;
    const unsigned g=expanding ? partials.size()/(32*ncols) : std::strtoul(argv[2],nullptr,0);
    const size_t result_off=expanding ? 0x10000 : 0x4000;
    const size_t result_size=expanding ? gold.size() : 4*ncols;
    const size_t stride=expanding ? partials.size() : g*192;
    if (!g || g>64 || code.empty() || code.size()>2048 || code.size()%4 ||
        !result_size || gold.size()%result_size || partials.size()!=stride*gold.size()/result_size ||
        (expanding && (partials.size()>32768 || partials.size()%(32*ncols) || gold.size()!=2*partials.size()))) return 2;
    const unsigned jobs=gold.size()/result_size;
    const size_t window_bytes=result_off+result_size;
    std::ofstream output(argv[5],std::ios::binary);
    Va12_sc4_compat dut;
    dut.clk=0; dut.rst=1;
    dut.epoch=2; dut.issue_valid=0; dut.issue_ticket=0;
    dut.mem_ready=1; dut.mem_rsp_valid=0; dut.mem_rsp_error=0;
    dut.prog_data=0;
    tick(dut); tick(dut); dut.rst=0; tick(dut);
    uint64_t total=0,reads=0,writes=0,fetches=0;
    unsigned max_latency=0,min_latency=std::numeric_limits<unsigned>::max();
    for (unsigned job=0;job<jobs;++job) {
        std::vector<uint8_t> mem(window_bytes);
        std::vector<bool> wrote(result_size/4);
        mem[0]=g;
        std::copy_n(partials.data()+job*stride,stride,mem.data()+64);
        dut.clk=0; dut.eval();
        for (unsigned timeout=0;!dut.issue_ready && timeout<64;++timeout)
            tick(dut);
        if (!dut.issue_ready) return 3;
        for (unsigned i=0;i<8;++i) dut.descriptor[i]=0;
        dut.descriptor[1]=base;
        dut.descriptor[2]=15;  // launch four 8-thread warps
        dut.issue_valid=1; dut.issue_ticket=job+1;
        tick(dut);
        dut.issue_valid=0;
        unsigned latency=1,nread=0,nwrite=0,nfetch=0;
        bool valid=false;
        std::array<uint8_t,16> response{};
        for (;latency<2000000 && !dut.complete && !dut.failed;++latency) {
            dut.mem_rsp_valid=valid;
            if (valid) std::memcpy(&dut.mem_rdata[0],response.data(),16);
            dut.mem_ready=!valid;
            dut.clk=0; dut.eval();
            const bool take=valid && dut.mem_rsp_ready;
            const bool issue=dut.mem_valid && dut.mem_ready;
            bool new_rsp=false;
            std::array<uint8_t,16> next{};
            if (issue) {
                const uint32_t addr=dut.mem_addr;
                if (addr<base || addr+16>base+window_bytes || (addr&15)) return 3;
                const auto a=addr-base;
                if (dut.mem_write) {
                    std::array<uint8_t,16> w{};
                    std::memcpy(w.data(),&dut.mem_wdata[0],w.size());
                    unsigned mask=dut.mem_mask;
                    if (a<result_off || (mask!=0xf && mask!=0xf0 && mask!=0xf00 && mask!=0xf000)) return 4;
                    const unsigned off=(a-result_off)/4+__builtin_ctz(mask)/4;
                    if (off>=wrote.size() || wrote[off]) return 4;
                    wrote[off]=true;
                    for (unsigned k=0;k<16;++k)
                        if (mask&(1u<<k)) mem[a+k]=w[k];
                    ++nwrite;
                } else {
                    if (a>=result_off) return 5;
                    std::copy_n(mem.data()+a,16,next.data());
                    ++nread;
                }
                new_rsp=true;
            }
            const bool fetch=dut.prog_en;
            const size_t pc=dut.prog_addr*4;
            dut.clk=1; dut.eval();
            if (fetch) {
                uint32_t insn=0;
                if (pc+4<=code.size()) std::memcpy(&insn,code.data()+pc,4);
                dut.prog_data=insn;
                ++nfetch;
            }
            if (take) valid=false;
            if (new_rsp) { valid=true; response=next; }
        }
        if (!dut.complete || dut.failed || !std::all_of(wrote.begin(),wrote.end(),[](bool b){return b;}) ||
            nwrite!=wrote.size() || dut.perf_retired_warps!=4 || dut.complete_epoch!=2 || dut.complete_ticket!=job+1) {
            std::cerr<<"SC retirement fail job="<<job<<" elapsed="<<latency<<" writes="<<nwrite
                     <<" fetches="<<nfetch<<" reads="<<nread<<" fault="<<unsigned(dut.failed)<<"\n";
            return 6;
        }
        if (!std::equal(mem.data()+result_off,mem.data()+result_off+result_size,gold.data()+job*result_size)) {
            std::cerr<<"SC byte mismatch job="<<job<<"\n";
            for (unsigned i=0;i<std::min<size_t>(32,wrote.size());++i) {
                uint32_t actual=0, expected=0;
                std::memcpy(&actual,mem.data()+result_off+4*i,4);
                std::memcpy(&expected,gold.data()+job*result_size+4*i,4);
                if (actual!=expected)
                    std::cerr<<"lane="<<i<<" actual="<<std::hex<<actual<<" expected="<<expected<<std::dec<<"\n";
            }
            return 7;
        }
        if (!output.write(reinterpret_cast<const char *>(mem.data()+result_off),result_size)) return 2;
        max_latency=std::max(max_latency,latency);
        min_latency=std::min(min_latency,latency);
        total+=latency; reads+=nread; writes+=nwrite; fetches+=nfetch;
    }
    std::cout<<(expanding ? "C29_SC_EXPAND_PASS jobs=" : "C29_SC_PASS jobs=")<<jobs<<" groups="<<g<<" bytes="<<gold.size()
             <<" total_cycles="<<total<<" min_cycles="<<min_latency<<" max_cycles="<<max_latency
             <<" read_requests="<<reads<<" write_requests="<<writes<<" fetches="<<fetches<<"\n";
}
