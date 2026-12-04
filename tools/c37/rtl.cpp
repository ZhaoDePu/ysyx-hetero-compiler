// Use the same AXI responder and IRQ/data scoreboard as C36.
#define main c36_unused_entry
#include "../c36/rtl.cpp"
#undef main

int main(int argc,char **argv) try {
    if(argc!=3) throw std::runtime_error("usage: native_rtl CASE WEIGHTS");
    std::vector<const char *> args(argv,argv+argc);
    args.push_back("+npc-ebreak-trap");
    Verilated::commandArgs(static_cast<int>(args.size()),args.data());
    Verilated::threadContextp()->threads(1);
    const std::string path=argv[1];
    const auto code=load(path+"/npc.bin");
    const auto vc=load(path+"/vc.bin");
    const auto meta=load(path+"/meta.bin");
    const auto input=load(path+"/static.bin");
    Context ctx;
    auto& t=ctx.t;
    constexpr uint64_t base=0x40000000, span=0x20000000;
    Bytes storage(span);
    c36_memory map{storage.data(),base,span,0};
    c36_stage job{};
    job.path=argv[1];
    if(meta.size()!=sizeof(job.meta) || vc.empty() || vc.size()>sizeof(job.vc))
        throw std::runtime_error("bad native fixture geometry");
    for(unsigned i=0;i<C36_STAGE_FIELDS;++i) job.meta[i]=packed(meta.data()+4*i);
    const uint64_t at=job.meta[C36_CONST];
    if(at>span || input.size()>span-at) throw std::runtime_error("static DDR range");
    auto weights=std::ifstream(argv[2],std::ios::binary|std::ios::ate);
    const auto weight_size=weights.tellg();
    if(weight_size<=0 || uint64_t(weight_size)>at) throw std::runtime_error("weight range");
    weights.seekg(0);
    if(!weights.read(reinterpret_cast<char *>(storage.data()),weight_size))
        throw std::runtime_error("truncated weights");
    std::copy(input.begin(),input.end(),storage.begin()+at);
    std::copy(vc.begin(),vc.end(),job.vc);
    job.vc_n=vc.size();
    if(c36_relocate(code.data(),code.size(),job.npc,&job.npc_n,base,span,
                    job.meta[C36_OUT],job.meta[C36_OUT_N],0))
        throw std::runtime_error("48-bit TMA relocation failed");
    t.ddr_base=base;t.ddr_limit=base+span-1;t.clk=0;t.rst=1;t.host_serialize=0;t.host_start=0;
    t.arready=0;t.awready=0;t.wready=0;t.rvalid=0;t.bvalid=0;
    t.rid=0;t.rlast=0;t.bresp=0;t.sc_prog_we=0;t.sc_bench_enable=1;t.rx_valid=0;t.fw_tcm_we=0;t.vc_cfg_we=0;
    for(int i=0;i<4;++i)tick(t);
    t.rst=0;
    for(int i=0;i<4;++i)tick(t);
    ctx.epoch=t.epoch;
    uint64_t cycles=0;
    return submit(&ctx,&map,&job,&cycles);
} catch(const std::exception &error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
