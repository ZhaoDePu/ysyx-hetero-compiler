// Replay packed fixtures through the frozen a12_tc_job (one-cycle Bond fixture).
#include "Va12_tc_job.h"
#include "verilated.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {
constexpr size_t line_size=64;
using Line=std::array<uint8_t,line_size>;

bool read(std::istream &f,void *p,size_t n) {
    return bool(f.read(static_cast<char *>(p), static_cast<std::streamsize>(n)));
}
uint32_t little32(const uint8_t *p) {
    return uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);
}
uint32_t field(const uint8_t *p,unsigned off,unsigned bits) {
    uint32_t v=0;
    for (unsigned i=0;i<bits;++i)
        v|=uint32_t((p[(off+i)/8]>>((off+i)%8))&1u)<<i;
    return v;
}
void tick(Va12_tc_job &s) {
    s.clk=0; s.eval();
    s.clk=1; s.eval();
}
}

int main(int argc,char **argv) {
    if (argc!=3) return 2;
    std::ifstream input(argv[1],std::ios::binary);
    std::ofstream output(argv[2],std::ios::binary);
    std::array<uint8_t,8> header{};
    if (!read(input,header.data(),header.size()) ||
         std::memcmp(header.data(),"TC29",4)!=0 || !output) return 2;
    const uint32_t n=little32(header.data()+4);
    if (!n || n>50000) return 2;
    Va12_tc_job dut;
    dut.rst=1;
    dut.issue_valid=0;
    dut.mem_ready=1;
    dut.mem_rsp_valid=0;
    dut.epoch=5;
    tick(dut); tick(dut);
    dut.rst=0; tick(dut);
    uint64_t cycles=0,reads=0,writes=0;
    unsigned lo=std::numeric_limits<unsigned>::max(),hi=0;
    for (uint32_t i=0;i<n;++i) {
        std::array<uint8_t,32> desc{};
        if (!read(input,desc.data(),desc.size())) return 2;
        const unsigned fold=1+field(desc.data(),115,1), m=field(desc.data(),110,5);
        const unsigned g=32u<<field(desc.data(),116,2), np=g/(4*fold);
        const uint32_t bases[5]={field(desc.data(),0,22),field(desc.data(),22,22),
            field(desc.data(),44,22),field(desc.data(),66,22),field(desc.data(),88,22)};
        const unsigned count[5]={3,np,np*fold,np*fold,m*3};
        std::array<std::vector<Line>,5> mem;
        for (unsigned j=0;j<5;++j) {
            mem[j].resize(count[j]);
            if (!read(input,mem[j].data(),line_size*mem[j].size())) return 2;
        }
        dut.clk=0; dut.eval();
        if (!dut.issue_ready) return 2;
        for (unsigned k=0;k<8;++k) dut.descriptor[k]=little32(desc.data()+4*k);
        dut.issue_ticket=i+1; dut.issue_valid=1;
        tick(dut);
        dut.issue_valid=0;
        Line response{};
        bool valid=false;
        unsigned nd=0,nw=0,lat=1;
        for (;lat<3000 && !dut.complete;++lat) {
            dut.mem_rsp_valid=valid;
            if (valid) std::memcpy(&dut.mem_rdata[0],response.data(),response.size());
            dut.clk=0; dut.eval();
            const bool captured=valid && dut.mem_rsp_ready;
            bool new_read=false;
            Line queued{};
            if (dut.mem_valid) {
                const uint32_t adr=dut.mem_addr;
                bool found=false;
                for (unsigned k=0;k<5;++k) {
                    if ((dut.mem_write != (k==4)) || adr<bases[k] ||
                        adr>=bases[k]+count[k]*line_size || (adr&63)) continue;
                    const unsigned row=(adr-bases[k])/line_size;
                    found=true;
                    if (k==4) {
                        Line got{};
                        std::memcpy(got.data(),&dut.mem_wdata[0],got.size());
                        if (got!=mem[k][row] || row!=nw) {
                            std::cerr<<"partial mismatch job="<<i<<" row="<<row<<"\n";
                            return 3;
                        }
                        output.write(reinterpret_cast<const char *>(got.data()),got.size());
                        ++nw;
                    } else {
                        queued=mem[k][row]; new_read=true; ++nd;
                    }
                    break;
                }
                if (!found || (new_read && valid && !captured)) return 4;
            }
            dut.clk=1; dut.eval();
            if (captured) valid=false;
            if (new_read) { valid=true; response=queued; }
        }
        if (!dut.complete || dut.failed || dut.complete_epoch!=5 || dut.complete_ticket!=i+1 ||
            nd!=count[0]+count[1]+count[2]+count[3] || nw!=count[4]) return 5;
        reads+=nd; writes+=nw; cycles+=lat; lo=std::min(lo,lat); hi=std::max(hi,lat);
    }
    output.flush();
    if (!output || input.peek()!=std::char_traits<char>::eof()) return 2;
    std::cout<<"C29_TC_PASS jobs="<<n<<" total_cycles="<<cycles<<" min_cycles="<<lo
             <<" max_cycles="<<hi<<" read_lines="<<reads<<" write_lines="<<writes<<"\n";
}
