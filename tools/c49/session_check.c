/* Exercise the shipping transport with deterministic device responses.
 * DRAM and Bond are ordinary private mappings. No UIO is opened. */
#define _GNU_SOURCE
#define main board_entry_unused
#include "../../runtime/gen3_v32/linux.c"
#undef main

#include <assert.h>

struct fixture {
    uint32_t r[G44_CONTROL_BYTES/4];
    struct official *official;
    unsigned target_starts,draft_starts,repairs,selected,legacy,mode,guess;
    unsigned phased,expect_tap,bad_result;
};

static uint32_t mock_read(void *ctx,unsigned at)
{
    return ((struct fixture *)ctx)->r[at/4];
}

static int mock_stage(void *ctx,const uint32_t *input,unsigned m,unsigned pos,unsigned bank)
{
    (void)input;(void)m;
    return bank<2?target_mirror(((struct fixture *)ctx)->official->io,bank,pos):0;
}

static void verify_target_kv(const struct official *o)
{
    const struct linux_io *io=o->io;
    const uint8_t *mem=io->pool.mem;
    const uint32_t pos=o->target->position;
    const unsigned bank=o->target->bank;
    for(unsigned l=0;l<6;l++) for(unsigned k=0;k<pos;k++){
        const uint8_t *ptr=mem+io->offset[G44_KV0+bank]+((size_t)l*io->max_ctx+k)*KV_RECORD;
        for(unsigned i=0;i<KV_RECORD;i++) assert(ptr[i]==(uint8_t)(1+l+k));
    }
}

static void mock_result(struct fixture *f)
{
    uint32_t *r=f->r;
    const unsigned epoch=r[G44_EPOCH/4]&255u;
    const unsigned m=r[G44_EPOCH/4]>>20&15u;
    const unsigned prefix=r[G44_EPOCH/4]>>16&15u;
    const unsigned pos=r[G44_SEQ/4];
    const unsigned ctx=r[G44_CONTEXT/4];
    const unsigned op=r[(G44_TCM+64)/4]&65535u;
    const unsigned commands=r[(G44_TCM+8)/4];
    const int candidate=r[G48_CFG/4]==1;
    r[G44_STATUS/4]=G44_IDLE|G44_DONE|G44_ALL_B|(epoch<<8)|((candidate?0u:prefix)<<16);
    r[G44_MBX/4]=G44_MAIL_READY|(epoch<<8)|((candidate?0u:prefix)<<16)|((1u<<m)-1u);
    r[G44_CYCLES/4]=123;
    if(op==0x0503u){
        assert(m==1 && prefix==1 && pos && ctx==(commands==16?pos-1:(uint32_t)(pos>1)));
        assert(r[(G44_TCM+88)/4]>>16==TAP_BLOCK+f->expect_tap*(f->official->io->hidden/16));
        const struct g44_span span=f->official->layout.region[G48_KV1];
        uint8_t *ptr=(uint8_t *)f->official->io->pool.mem+
            (span.addr-f->official->io->pool.address)+pos*KV_RECORD;
        if(commands==16){
            f->draft_starts++;
            r[G44_SLOTS/4]=f->guess;
        }else{
            assert(commands==9);
            f->repairs++;
        }
        memset(ptr,(int)pos,KV_RECORD);
        if(f->phased==1 && commands==9) f->expect_tap++;
        return;
    }
    f->target_starts++;
    assert(ctx==pos);
    struct linux_io *io=f->official->io;
    const unsigned bank=f->official->target->bank^1;
    if(prefix) for(unsigned l=0;l<6;l++) for(unsigned i=0;i<m;i++){
        uint8_t *row=(uint8_t *)io->pool.mem+io->offset[G44_KV0+bank]+
                     ((size_t)l*io->max_ctx+pos+i)*KV_RECORD;
        memset(row,(int)(1+l+pos+i),KV_RECORD);
    }
    for(unsigned i=0;i<m;i++) r[G44_SLOTS/4+4*i]=100u+i;
    if(candidate){
        assert(m==2 && prefix==2);
        r[G48_CFG/4]=0;
        r[G48_RESP_COOKIE/4]=r[G48_REQ_COOKIE/4];
        r[G48_STATUS/4]=G48_PENDING|G48_DRAINED|3;
        r[G44_SLOTS/4]=f->mode==2?f->official->ids[f->guess]:100;
        if(f->bad_result){
            r[G44_ERROR/4]=6;
            r[G44_STATUS/4]=G44_IDLE|G44_FAULT|G44_ALL_B;
            r[G48_STATUS/4]=G48_DRAINED|G48_PFX_FAULT;
        }
        f->expect_tap=0;
    }else{
        if(f->phased==1) f->expect_tap=0;
    }
}

static void mock_write(void *ctx,unsigned at,uint32_t value)
{
    struct fixture *f=ctx;
    uint32_t *r=f->r;
    r[at/4]=value;
    if(at==G44_CTRL && value==G44_START) mock_result(f);
    if(at==G44_CTRL && value==G44_SWAP) {r[G44_BANK/4]^=15; f->legacy++;}
    if(at==G48_SELECT){
        assert(value&G48_COMMIT);
        assert(r[G48_STATUS/4]==(G48_PENDING|G48_DRAINED|3));
        assert(r[G48_SELECT_COOKIE/4]==r[G48_RESP_COOKIE/4]);
        const unsigned kept=value&15;
        assert(kept==f->mode);
        r[G48_VISIBLE_POS/4]=r[G44_SEQ/4]+kept;
        r[G48_STATUS/4]=G48_DRAINED;
        f->selected++;
    }
}

static void verify_rows(const struct official *o,uint32_t n)
{
    const uint8_t *base=o->io->pool.mem;
    const uint64_t off=o->layout.region[G48_KV0].addr-o->io->pool.address;
    for(uint32_t i=0;i<n;i++)
        for(unsigned j=0;j<KV_RECORD;j++) assert(base[off+i*KV_RECORD+j]==i+1);
    assert(base[off+n*KV_RECORD]==0);
    assert(o->history==n);
}

int main(int argc,char **argv)
{
    assert(argc==4);
    const unsigned h=(unsigned)strtoul(argv[1],NULL,10);
    assert(h==1024 || h==2048);
    const uint64_t base=h==1024?UINT64_C(0x40000000):UINT64_C(0x800000000);
    const uint64_t span=h==1024?UINT64_C(0x20000000):UINT64_C(0x60000000);
    void *pool=mmap(NULL,span,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_PRIVATE,-1,0);
    void *bond=mmap(NULL,0x100000,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_PRIVATE,-1,0);
    assert(pool!=MAP_FAILED && bond!=MAP_FAILED);
    struct linux_io io={.pool={.mem=pool,.size=span,.address=base},
                        .bond={.mem=bond,.size=0x100000},.hidden=h,.max_ctx=2048};
    io.size[G44_W4]=0x14000000;
    io.offset[G44_META]=0x14000000;
    io.size[G44_META]=0x02000000;
    io.offset[G44_AUX]=0x16000000;
    io.size[G44_AUX]=0x10000;
    io.offset[G44_STATE0]=0x18000000;
    io.offset[G44_STATE1]=0x19400000;
    io.offset[G44_KV0]=0x1a800000;
    io.offset[G44_KV1]=0x1b600000;
    io.size[G44_STATE0]=io.size[G44_STATE1]=20201472;
    io.size[G44_KV0]=io.size[G44_KV1]=13369344;
    struct g44_span regions[G44_REGIONS]={{0}};
    for(unsigned i=0;i<G44_REGIONS;i++)
        regions[i]=(struct g44_span){base+io.offset[i],io.size[i]};
    struct fixture f={0};
    f.r[G44_MAGIC/4]=G3_MAGIC;
    f.r[G44_VERSION/4]=G44_ABI;
    f.r[G44_STATUS/4]=G44_IDLE|G44_ALL_B;
    f.r[G44_CAPS/4]=0x5cbf;
    f.r[G44_BUILD/4]=P5M2_BUILD;
    io.control.mem=f.r;
    const struct g44_io api={&f,mock_read,mock_write,NULL,mock_stage};
    struct g44_board target;
    regions[G44_FP16]=(struct g44_span){0,0};
    assert(!g44_open(&target,&api,regions,h,2048,10000,10,0));
    struct options opt={.program=argv[2],.official_dir=argv[3]};
    uint8_t active[G3_MAX_IMAGE];
    size_t length;
    struct g3_program p;
    struct mtp_plans plans={0};
    assert(!read_file(opt.program,active,sizeof(active),&length));
    assert(!g44_parse(&p,active,length,target.caps));
    assert(!load_mtp_plans(&plans,&p,opt.program,4,target.caps));
    const uint32_t caps=target.caps;
    assert(effective_mtp(&opt,caps,P5M2_BUILD)==2);
    assert(effective_mtp(&opt,0xcbf,0)==1);
    assert(effective_mtp(&opt,0xc3f,0)==1);
    opt.mtp=1;
    assert(effective_mtp(&opt,caps,P5M2_BUILD)==1);
    opt.mtp=0;
    assert(signed_official(&opt,&io,2));
    f.r[G44_BUILD/4]=0;
    assert(!signed_official(&opt,&io,2));
    f.r[G44_BUILD/4]=P5M2_BUILD;
    struct official o={0};
    f.official=&o;
    assert(!official_open(&o,&io,&target,&opt,&plans,4));
    const uint32_t prompt[4]={198,13,314,10};
    uint32_t out[4]={0};
    struct g44_mail mail;
    unsigned delivered;
    f.phased=1;
    assert(!official_prefill(&o,prompt,4,out,&mail));
    verify_rows(&o,3);
    verify_target_kv(&o);
    assert(target.position==4 && o.tap_slot==3 && f.target_starts==1 && f.repairs==3);
    f.phased=0;
    f.mode=1;f.expect_tap=3;f.guess=15;
    assert(!official_batch(&o,100,out,&delivered,&mail) && delivered==1 && out[0]==100);
    verify_rows(&o,4);
    verify_target_kv(&o);
    assert(target.position==5 && o.tap_slot==0 && f.selected==1 && f.target_starts==2);
    f.mode=2;f.expect_tap=0;
    assert(!official_batch(&o,100,out,&delivered,&mail) && delivered==2 && out[1]==101);
    verify_rows(&o,6);
    verify_target_kv(&o);
    assert(target.position==7 && o.tap_slot==1 && f.selected==2 && f.target_starts==3);
    unsigned special=0;
    for(;special<SHORTLIST;special++) if(o.ids[special]==248046u) break;
    assert(special<SHORTLIST);
    f.guess=special;f.expect_tap=1;
    assert(!official_batch(&o,100,out,&delivered,&mail) && delivered==1);
    verify_rows(&o,7);
    assert(target.position==8 && f.selected==2 && f.target_starts==4 && f.legacy==2);
    f.expect_tap=0;
    o.control.policy=MTP_OFF;
    assert(!official_decode(&o,100,out,&delivered,&mail) && delivered==1 && !o.last_spec);
    verify_rows(&o,8);
    verify_target_kv(&o);
    f.mode=2;f.guess=15;f.expect_tap=0;
    o.control.policy=MTP_ALWAYS;
    assert(!official_decode(&o,100,out,&delivered,&mail) && delivered==2 && o.last_spec);
    verify_rows(&o,10);
    verify_target_kv(&o);
    assert(target.position==11 && o.control.switches==1 && f.selected==3);
    f.guess=15; f.bad_result=1; f.expect_tap=1;
    assert(official_batch(&o,100,out,&delivered,&mail) && !delivered);
    verify_rows(&o,10);
    verify_target_kv(&o);
    assert(target.position==11 && target.poisoned && f.selected==3);
    assert(!munmap(pool,span) && !munmap(bond,0x100000));
    printf("PASS %u dimensions, allocation, 4-slot prefill, PFX p1/p2, EOS singleton, M2 -> M1 -> M2 target/companion bytes, SLVERR draft isolation\n",h);
    return 0;
}
