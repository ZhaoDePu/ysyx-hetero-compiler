// Standalone transport fixture for the fitted C37 image. There is one start edge.
#define main c36_unused_entry
#include "../c36/rtl.cpp"
#undef main

namespace {
uint32_t read32(const Bytes &v,size_t pos) {
    if(pos+4>v.size()) throw std::runtime_error("truncated model metadata");
    return packed(v.data()+pos);
}
struct HiddenCheck {
    std::array<Bytes,24> values;
    uint32_t slot[2];
    unsigned layer=0, seen=0, width=4096, stop=24;

    void line(uint32_t at,const uint8_t *data) {
        for(unsigned i=0;i<2;++i) if(at>=slot[i] && at<slot[i]+width) {
            if(layer>=stop || i!=((layer+1)&1) || at!=slot[i]+seen)
                throw std::runtime_error("out-of-order hidden output after layer "+std::to_string(layer));
            const auto mismatch=std::mismatch(data,data+64,values[layer].data()+seen);
            if(mismatch.first!=data+64)
                throw std::runtime_error("live hidden mismatch after layer "+std::to_string(layer)
                    +" at byte "+std::to_string(seen+unsigned(mismatch.first-data))
                    +" got "+std::to_string(*mismatch.first)+" expected "+std::to_string(*mismatch.second));
            seen+=64;
            if(seen==width) {
                std::cout<<"{\"event\":\"layer_hidden_exact\",\"layer\":"<<layer<<",\"bytes\":"<<width<<"}\n"<<std::flush;
                ++layer;seen=0;
            }
        }
    }
};
}

int main(int argc,char** argv) try {
    if(argc!=3 && argc!=4) throw std::runtime_error("usage: model_rtl DIR WEIGHTS [DDR_BASE]");
    std::vector<const char*> args(argv,argv+argc);
    args.push_back("+npc-ebreak-trap");
    Verilated::commandArgs(int(args.size()),args.data());
    Verilated::threadContextp()->threads(1);
    const std::string path=argv[1];
    auto file=[&](const char *name){return load(path+"/"+name);};
    const auto npc=file("npc.bin"),vc=file("vc.bin"),params=file("board.bin"),input=file("input.bin");
    const bool probe=std::getenv("C37_L3_PROBE")!=nullptr;
    const bool l0=std::getenv("C38_L0_PROBE")!=nullptr;
    const bool head=std::getenv("C41_HEAD_PROBE")!=nullptr;
    const bool profile=std::getenv("C38_PROFILE")!=nullptr;
    const char *fault_mode=std::getenv("C37_FAULT");
    const bool bad_b=fault_mode && std::string(fault_mode)=="B";
    const bool nan=fault_mode && std::string(fault_mode)=="NaN";
    bool injected=false;
    const auto constants=file("constants.bin"),table=file("C31L.bin");
    const uint32_t weights_n=read32(params,0), peak=read32(params,4), const_off=read32(params,8);
    const uint32_t hidden=read32(params,12), hidden2=read32(params,16),state=read32(params,20);
    const uint32_t kv=read32(params,24),result=read32(params,28),token=read32(params,32);
    const uint64_t base=argc==4 ? std::stoull(argv[3],nullptr,0):0x40000000;
    const bool low=base==0x40000000;
    const uint64_t span=low ? 0x20000000:0x60000000;
    uint64_t end;
    if(c36_window(base,span,&end)) throw std::runtime_error("DDR aperture rejected");
    const uint64_t width=input.size();
    if(npc.size()>16384 || vc.size()!=4096 || peak>(low?496u:1280u)*1048576u || (width!=4096 && width!=8192)
       || weights_n!=hidden || const_off+constants.size()>hidden2 || result+64>peak || hidden2+width>peak)
        throw std::runtime_error("deployment image/storage bounds");
    Bytes storage(peak);
    auto weights=std::ifstream(argv[2],std::ios::binary);
    if(!weights.read(reinterpret_cast<char*>(storage.data()),weights_n) ||
       weights.get()!=std::char_traits<char>::eof()) throw std::runtime_error("wrong packed weights length");
    std::copy(constants.begin(),constants.end(),storage.begin()+const_off);
    const unsigned first_layer=head?24:probe?3:0, stop_layer=probe?4:(l0?1:24);
    std::copy(input.begin(),input.end(),storage.begin()+(probe?hidden2:hidden));
    if(nan) {
        storage[hidden+2]=0xc0;
        storage[hidden+3]=0x7f;
    }
    const uint32_t layout_at=read32(file("load.bin"),36);
    const unsigned position=read32(npc,layout_at+68);
    const unsigned bank=read32(npc,layout_at+64);
    const bool private_views=read32(npc,layout_at+4)==layout_at+88;
    const unsigned history_valid=private_views?read32(npc,layout_at+84):0;
    if(position>=128 || bank>1 || history_valid>position)
        throw std::runtime_error("invalid position or saved history lineage");
    Bytes prior;
    if(probe) {
        prior=file("history.bin");
        if(prior.size()!=position*1088u) throw std::runtime_error("unexpected native history size");
        std::copy(prior.begin(),prior.end(),storage.begin()+kv);
    }
    constexpr unsigned dn_stride=1122304, dn_bank=18*dn_stride;
    if(position && !probe && !l0) {
        const auto dn=file("dn-active.bin"), history=file("kv-active.bin");
        if(dn.size()!=dn_bank || history.size()!=6*128u*1088 ||
           state+2*dn_bank>peak || kv+history.size()>peak)
            throw std::runtime_error("bad active model state image");
        std::copy(dn.begin(),dn.end(),storage.begin()+state+dn_bank*bank);
        std::copy(history.begin(),history.end(),storage.begin()+kv);
    }
    if(history_valid) {
        const auto views=file("views-active.bin");
        const uint64_t view_base=hidden2-6*4*128*1024;
        if(views.size()!=6*4*128*1024 || view_base<state || view_base+views.size()>peak)
            throw std::runtime_error("bad decoded history image");
        std::copy(views.begin(),views.end(),storage.begin()+view_base);
    }
    const size_t active=state+bank*dn_bank;
    Bytes live(storage.begin()+active,storage.begin()+active+dn_bank);
    Bytes raw_cache(storage.begin()+kv,storage.begin()+kv+6*128u*1088);
    HiddenCheck hidden_ref{};
    hidden_ref.width=width; hidden_ref.layer=first_layer; hidden_ref.stop=stop_layer;
    hidden_ref.slot[0]=hidden;
    hidden_ref.slot[1]=hidden2;
    for(unsigned i=first_layer;i<stop_layer;++i) {
        char name[40];std::snprintf(name,sizeof name,"L%02u-hidden.gold",i);
        hidden_ref.values[i]=file(name);
        if(hidden_ref.values[i].size()!=width) throw std::runtime_error("wrong hidden oracle width");
    }
    Context c;
    auto &t=c.t;
    t.ddr_base=base;t.ddr_limit=end;t.clk=0;t.rst=1;t.host_serialize=0;t.host_start=0;
    t.arready=0;t.awready=0;t.wready=0;t.rvalid=0;t.bvalid=0;
    t.rid=0;t.rlast=0;t.bresp=0;t.sc_prog_we=0;t.sc_bench_enable=1;t.rx_valid=0;t.fw_tcm_we=0;t.vc_cfg_we=0;
    for(int i=0;i<4;++i)tick(t);
    t.rst=0;
    for(int i=0;i<4;++i)tick(t);
#ifdef C41_A15
    for(unsigned i=0;i<npc.size();i+=64) {
        t.rx_valid=1;t.rx_addr=i;
        for(unsigned j=0;j<16;++j)
            t.rx_data[j]=i+4*j+4<=npc.size()?packed(npc.data()+i+4*j):0;
        t.eval();
        unsigned timeout=0;
        while(!t.rx_ready) {
            if(++timeout>=128) throw std::runtime_error("A15 code load stalled");
            tick(t);
        }
        if(t.rx_error) throw std::runtime_error("A15 rejected code upload");
        tick(t);t.rx_valid=0;tick(t);
    }
    for(unsigned i=0;i<16;++i) tick(t);
#else
    for(unsigned i=0;i<npc.size()/4;++i) {
        t.fw_tcm_we=1;t.fw_tcm_addr=i;t.fw_tcm_data=packed(npc.data()+4*i);tick(t);
    }
    t.fw_tcm_we=0;
#endif
    for(unsigned i=0;i<vc.size()/4;++i) {
        t.vc_cfg_we=1;t.vc_cfg_addr=i;t.vc_cfg_data=packed(vc.data()+4*i);
        t.eval();
        unsigned timeout=0;
        while(!t.vc_cfg_ready) {
            if(++timeout>=100) throw std::runtime_error("VC upload timeout");
            tick(t);
        }
        tick(t);
    }
    t.vc_cfg_we=0;
    for(int i=0;i<8;++i)tick(t);
    const uint32_t epoch=t.epoch+1;
    t.host_start=1;tick(t);t.host_start=0;
    std::array<Burst,32> read{};
    std::deque<Burst> write;
    std::deque<uint64_t> response;
    std::ofstream write_trace;
    if(const char *trace=std::getenv("C41_WRITE_TRACE")) {
        write_trace.open(trace,std::ios::binary);
        if(!write_trace) throw std::runtime_error("cannot open write trace");
    }
    std::ofstream engine_trace;
    if(const char *trace=std::getenv("C41_ENGINE_TRACE")) {
        engine_trace.open(trace,std::ios::binary);
        if(!engine_trace) throw std::runtime_error("cannot open engine trace");
    }
    uint64_t rd=0,wr=0,busy=0,vec=0,tma=0,last_b=0,jobs=0,pushes=0,mb=0,acks=0;
    uint64_t all_idle=0, simultaneous_compute=0, compute_dma=0;
    uint32_t pc=0;
    uint32_t latest_value=~0u;
    int id=-1;
    std::array<uint32_t,16> recent{};
    unsigned n_pc=0, vc_tag=0;
    struct Profile {
        uint64_t wall=0, tc=0, dma=0, idle=0, overlap=0;
        std::array<uint64_t,7> push{}, cpu{}, idle_cpu{};
        std::array<uint64_t,1025> vc{}, vc_jobs{};
    };
    std::array<Profile,25> phases{};
    constexpr uint64_t latency=80;
    for(uint64_t cycles=1;cycles<450000000;++cycles) {
        t.arready=1;t.awready=write.size()<32;t.wready=!write.empty();
        t.bvalid=!response.empty() && response.front()<=cycles;
        t.bresp=bad_b && !injected && t.bvalid && (!probe || hidden_ref.layer==stop_layer) ? 2:0;
        if(id<0)for(unsigned j=0;j<32;++j) {
            const unsigned k=(cycles+j*17)%32;
            if(read[k].n && read[k].ready<=cycles) {id=k;break;}
        }
        t.rvalid=id>=0;
        if(t.rvalid) {
            const auto &b=read[id];t.rid=id;t.rlast=b.n==1;
            for(unsigned j=0;j<16;++j)t.rdata[j]=packed(storage.data()+b.offset+4*j);
        }
        t.eval();
        if(t.fault || t.timeout_irq) {
            if(!t.timeout_irq && t.irq && !t.active && ((bad_b && injected) || nan)) {
                const bool intact=std::equal(live.begin(),live.end(),storage.begin()+active);
                if(!intact || (probe && !std::equal(prior.begin(),prior.end(),storage.begin()+kv)))
                    throw std::runtime_error("failure advanced committed state");
                std::cout<<"{\"event\":\"rejected\",\"fault\":\""<<fault_mode<<"\",\"starts\":1,\"epoch\":"
                         <<t.epoch<<",\"cycles\":"<<cycles<<",\"state_unchanged\":true}\n";
                return 0;
            }
            std::cerr<<"epoch="<<t.epoch<<" flags="<<t.bench_fault_flags<<" npc_pc="<<pc
                     <<" vc_pc="<<t.bench_vc_pc<<" last mailbox="<<latest_value
                     <<" pushes="<<pushes<<" jobs="<<jobs<<" cycles="<<cycles<<"\n";
            for(auto x:recent) std::cerr<<std::hex<<x<<' ';
            std::cerr<<std::dec<<'\n';
            throw std::runtime_error("frozen P3-M2 signaled failure");
        }
        if(npc_last_pc!=pc) {pc=npc_last_pc;recent[n_pc++%recent.size()]=pc;}
        if(engine_trace.is_open() && t.bench_compute_store) {
            const uint32_t at=t.bench_compute_addr|(t.bench_compute_is_vc?0x80000000u:0u);
            engine_trace.write(reinterpret_cast<const char *>(&at),sizeof at);
            for(unsigned i=0;i<16;++i) {
                const uint32_t word=t.bench_compute_data[i];
                engine_trace.write(reinterpret_cast<const char *>(&word),sizeof word);
            }
            if(!engine_trace) throw std::runtime_error("short engine trace");
        }
        const bool tc=t.bench_tc_busy, vc_busy=t.bench_vc_busy, dma=t.bench_tma_busy;
        busy+=tc;vec+=vc_busy;tma+=dma;jobs+=t.bench_tc_done;
        all_idle+=!(tc || vc_busy || dma);
        simultaneous_compute+=tc && vc_busy;
        compute_dma+=(tc || vc_busy) && dma;
        if(profile) {
            auto &p=phases[hidden_ref.layer];
            const auto cpu=t.bench_cpu_kind;
            ++p.wall;p.tc+=tc;p.dma+=dma;
            p.overlap+=(tc||vc_busy)&&dma;
            ++p.cpu[cpu];
            if(!(tc||vc_busy||dma)){++p.idle;++p.idle_cpu[cpu];}
            // A VC acceptance happens with the current job idle. Attribute
            // the following cycles, including its adapter, to the new entry.
            if(vc_busy) ++p.vc[vc_tag];
            if(t.bench_vc_issue){vc_tag=t.bench_vc_tag;++p.vc_jobs[vc_tag];}
            if(t.bench_push) ++p.push[t.bench_queue];
        }
        if(t.bench_push) {
            ++pushes;
            if(t.bench_queue>=5) throw std::runtime_error("unexpected SC/NET");
        }
        if(t.bench_tc_result) {
            if(t.bench_result_epoch!=epoch) throw std::runtime_error("stale result epoch");
            ++mb; latest_value=t.bench_result_word;
        }
        if(t.bench_mailbox_ack && ++acks!=t.bench_ack_word)
            throw std::runtime_error("mailbox ACK sequence");
        if(t.irq) {
            if(t.epoch!=epoch || t.active || !last_b || last_b>=cycles || !response.empty() || !write.empty()
               || t.bench_sc_cycles || hidden_ref.layer!=stop_layer || ((bad_b||nan)&&!t.fault)
               || (!probe && !l0 && (packed(storage.data()+result)!=token || latest_value!=token))
               || mb!=acks || mb!=jobs+((probe||l0)?0:5))
                throw std::runtime_error("incorrect token, premature IRQ, or incomplete execution");
            uint64_t checked=(stop_layer-first_layer)*width+((probe||l0)?0:4);
            for(unsigned i=first_layer;i<stop_layer;++i) {
                const uint32_t meta=read32(table,64+i*16), info=read32(table,72+i*16);
                const unsigned slot=info>>16;
                const bool attention=(meta&0xff00)!=0;
                for(const char *suffix : (attention?std::vector<const char*>{"kv"}:std::vector<const char*>{"dn","conv"})) {
                    char name[40];std::snprintf(name,sizeof name,"L%02u-%s.gold",i,suffix);
                    const auto gold=file(name);
                    const size_t at=attention?kv+(slot*128u+position)*1088u : state+(18u*(bank^1u)+slot)*dn_stride
                                     +(std::string(suffix)=="conv"?1048576u:0);
                    if(at+gold.size()>peak || !std::equal(gold.begin(),gold.end(),storage.begin()+at))
                        throw std::runtime_error(std::string("persistent state differs in ")+name);
                    checked+=gold.size();
                }
            }
            if(!std::equal(live.begin(),live.end(),storage.begin()+active))
                throw std::runtime_error("active DeltaNet shadow source changed");
            for(unsigned slot=0;slot<6;++slot) {
                const auto live_at=kv+slot*128u*1088;
                const auto copy_at=slot*128u*1088;
                if(!std::equal(raw_cache.begin()+copy_at,raw_cache.begin()+copy_at+position*1088,
                               storage.begin()+live_at))
                    throw std::runtime_error("native KV8 history changed");
                if(position && (!probe || slot==0)) checked+=position*1088;
            }
            if(profile) for(unsigned i=0;i<phases.size();++i) {
                const auto &p=phases[i];
                if(!p.wall) continue;
                std::cout<<"{\"event\":\"profile\",\"stage\":"<<i
                    <<",\"wall\":"<<p.wall<<",\"tc\":"<<p.tc<<",\"dma\":"<<p.dma
                    <<",\"idle\":"<<p.idle<<",\"compute_dma\":"<<p.overlap;
                auto array=[](const auto &v) {
                    std::cout<<'[';
                    for(unsigned j=0;j<v.size();++j) std::cout<<(j?",":"")<<v[j];
                    std::cout<<']';
                };
                std::cout<<",\"push\":"; array(p.push);
                std::cout<<",\"npc_port\":"; array(p.cpu);
                std::cout<<",\"idle_npc\":"; array(p.idle_cpu);
                std::cout<<",\"vc\":[";
                bool sep=false;
                for(unsigned k=0;k<p.vc.size();++k) if(p.vc[k]||p.vc_jobs[k]) {
                    std::cout<<(sep?",":"")<<'['<<k<<','<<p.vc[k]<<','<<p.vc_jobs[k]<<']';
                    sep=true;
                }
                std::cout<<"]}\n";
            }
            std::cout<<"{\"event\":\""<<(probe?"history_probe":l0?"l0_probe":head?"head_probe":"commit")<<"\",\"starts\":1,\"token\":"<<token<<",\"cycles\":"<<cycles
                     <<",\"position\":"<<position<<",\"history_valid\":"<<history_valid<<",\"tc_busy\":"<<busy<<",\"vc_busy\":"<<vec<<",\"tma_busy\":"<<tma
                     <<",\"sc_cycles\":0,\"last_b\":"<<last_b<<",\"tc_jobs\":"<<jobs
                     <<",\"mailbox\": "<<mb<<",\"ddr_read_bytes\":"<<rd<<",\"ddr_write_bytes\":"<<wr
                     <<",\"all_engines_idle\":"<<all_idle<<",\"tc_vc_overlap\":"<<simultaneous_compute
                     <<",\"compute_dma_overlap\":"<<compute_dma<<",\"vq_pushes\":"<<pushes
                     <<",\"result_bytes_checked\":"<<((probe||l0)?0:4)
                     <<",\"verified_bytes\":"<<checked<<",\"ddr_diff_bytes\":0}\n";
            return 0;
        }
        const bool ar=t.arvalid&&t.arready,aw=t.awvalid&&t.awready,r=t.rvalid&&t.rready,
                   w=t.wvalid&&t.wready,b=t.bvalid&&t.bready;
        const auto araddr=t.araddr,awaddr=t.awaddr;
        const unsigned arid=t.arid,arn=t.arlen+1,awn=t.awlen+1;
        const auto strobes=t.wstrb;
        const bool final=t.wlast, b_error=t.bresp!=0;
        std::array<uint32_t,16> data{};
        if(w)for(unsigned j=0;j<16;++j)data[j]=t.wdata[j];
        tick(t);
        if(r) {auto &q=read[id];q.offset+=64;--q.n;rd+=64;id=-1;}
        if(ar) {
            if(araddr<base || araddr-base+64*arn>peak || read[arid].n)
                throw std::runtime_error("bad or duplicate AXI read");
            read[arid]={araddr-base,cycles+latency,arn};
        }
        if(b){last_b=cycles;response.pop_front();injected|=b_error;}
        if(w) {
            auto &q=write.front();
            if(final!=(q.n==1) || strobes!=UINT64_MAX) throw std::runtime_error("AXI write framing");
            auto *dest=storage.data()+q.offset;
            for(unsigned j=0;j<64;++j)dest[j]=uint8_t(data[j/4]>>(8*(j%4)));
            if(write_trace.is_open()) {
                uint32_t at=uint32_t(q.offset);
                write_trace.write(reinterpret_cast<const char *>(&at),sizeof at);
                write_trace.write(reinterpret_cast<const char *>(dest),64);
                if(!write_trace) throw std::runtime_error("short write trace");
            }
            hidden_ref.line(q.offset,dest);
            wr+=64;q.offset+=64;
            if(--q.n==0){write.pop_front();response.push_back(cycles+latency);}
        }
        if(aw) {
            if(awaddr<base+weights_n || awaddr-base+64*awn>peak ||
               (awaddr-base<const_off+constants.size() && awaddr-base+64*awn>const_off))
                throw std::runtime_error("AXI write outside permitted scratch/state");
            write.push_back({awaddr-base,0,awn});
        }
    }
    throw std::runtime_error("single-start run reached timeout");
} catch(const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
