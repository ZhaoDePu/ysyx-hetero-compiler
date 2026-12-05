#include "board.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

enum injection { OK, STALE, LATE_B, ERROR, BAD_PREFIX, REPLAY_MISMATCH };

struct sim {
    uint32_t r[G44_CONTROL_BYTES/4];
    uint32_t input[4];
    unsigned m,cycles,starts,swaps,cancels,idx,commit_mode,blocked;
    enum injection inject;
};

static uint32_t read32(void *raw,unsigned off)
{
    const struct sim *s=raw;
    assert(off<G44_CONTROL_BYTES && off%4==0);
    return s->r[off/4];
}
static void write32(void *raw,unsigned off,uint32_t data)
{
    struct sim *s=raw;
    const uint32_t ctl=s->r[G44_EPOCH/4];
    if(off!=G44_CTRL){ s->r[off/4]=data; return; }
    switch(data){
    case G44_START:
        assert(s->r[G44_STATUS/4]&G44_IDLE);
        assert((ctl>>20&15u)==s->m);
        assert((ctl>>24&15u)==(1u<<s->m)-1);
        assert(s->r[G44_SEQ/4]==s->idx && s->r[G44_CONTEXT/4]==s->idx);
        assert(s->r[G44_BASE/4+1]==1u && s->r[G44_BASE/4+3]==1u);
        s->r[G44_STATUS/4]=G44_RUNNING|((ctl&255u)<<8);
        s->r[G44_MBX/4]=0;
        s->r[G44_ERROR/4]=0;
        s->cycles=0; s->starts++;
        break;
    case G44_CANCEL:
        s->cancels++;
        s->r[G44_STATUS/4]=G44_IDLE|G44_CANCEL_DRAINED|G44_ALL_B;
        s->r[G44_MBX/4]=0;
        s->r[G44_ERROR/4]=0;
        break;
    case G44_SWAP:
        assert(s->r[G44_STATUS/4]&G44_ALL_B);
        assert(s->r[G44_MBX/4]&G44_MAIL_READY);
        assert((s->r[G44_MBX/4]>>8&255u)==(ctl&255u));
        assert(s->r[G44_MBX/4]>>16&15u);
        s->r[G44_BANK/4]^=15u;
        s->idx+=ctl>>16&15u;
        s->swaps++;
        break;
    default: assert(!"unexpected control write");
    }
}
static void tick(void *raw)
{
    struct sim *s=raw;
    if(!(s->r[G44_STATUS/4]&G44_RUNNING) || ++s->cycles!=3) return;
    const uint32_t ctl=s->r[G44_EPOCH/4];
    unsigned e=ctl&255u,p=ctl>>16&15u;
    if(s->inject==STALE) e=(e-1u)&255u;
    if(s->inject==BAD_PREFIX) p=(p+1)&15u;
    if(s->inject==ERROR){
        s->r[G44_STATUS/4]=G44_IDLE|G44_FAULT|G44_ALL_B|(e<<8);
        s->r[G44_ERROR/4]=6;
        return;
    }
    s->r[G44_STATUS/4]=G44_IDLE|G44_DONE|(e<<8)|(p<<16);
    if(s->inject!=LATE_B){
        s->r[G44_STATUS/4]|=G44_ALL_B;
        s->r[G44_MBX/4]=G44_MAIL_READY|(e<<8)|(p<<16)|((1u<<s->m)-1);
    }
    s->r[G44_CYCLES/4]=900;
    s->r[(G44_CYCLES+4)/4]=1;
    for(unsigned i=0;i<s->m;i++){
        const unsigned base=G44_SLOTS/4+4*i;
        s->r[base]=s->input[i]+1+(s->inject==REPLAY_MISMATCH && p!=0);
        s->r[base+1]=0xffffc000u;
        s->r[base+2]=s->input[i]+1;
    }
    if(ctl&(1u<<28)) s->r[G44_MBX/4]|=G44_MAIL_TOP16;
    s->r[G44_COUNTERS/4+8]=321;
}
static int stage(void *raw,const uint32_t *tokens,unsigned m,unsigned pos,unsigned bank)
{
    struct sim *s=raw;
    assert(pos==s->idx);
    s->m=m;
    s->commit_mode=bank;
    memcpy(s->input,tokens,m*sizeof(*tokens));
    return 0;
}
static size_t load(const char *name,uint8_t *ptr)
{
    FILE *f=fopen(name,"rb");
    assert(f);
    const size_t n=fread(ptr,1,16384,f);
    assert(n<16384 && feof(f) && !ferror(f));
    assert(!fclose(f));
    return n;
}
int main(int argc,char **argv)
{
    assert(argc==6);
    const struct g44_span d[G44_REGIONS]={
        {0x100000000u,4096},{0x101000000u,4096},{0x102000000u,4096},
        {0x104000000u,21000000},{0x106000000u,21000000},
        {0x108000000u,900000},{0x109000000u,900000},{0x110000000u,4096}};
    for(unsigned test=1;test<6;test++){
        struct sim s={0};
        struct g44_board board;
        struct g3_program p;
        struct g44_mail m;
        uint8_t image[16384];
        uint32_t draft[3]={101,102,103},output[4];
        unsigned found;
        const size_t bytes=load(argv[test],image);
        const struct g44_io io={&s,read32,write32,tick,stage};
        s.r[G44_MAGIC/4]=G3_MAGIC; s.r[G44_VERSION/4]=G44_ABI;
        s.r[G44_CAPS/4]=0xfffu; s.r[G44_STATUS/4]=G44_IDLE;
        s.r[G44_EPOCH/4]=0xffu; /* exercise low-byte visible epoch wrap */
        assert(!g44_parse(&p,image,bytes,0xfffu));
        if(test==5){
            assert(g44_parse(&p,image,bytes,0xfbfu)==-1);
            assert(!g44_parse(&p,image,bytes,0xfffu));
        }
        assert(g44_open(&board,&io,d,1024,128,50000000,8,100)==-1);
        assert(!s.starts && !s.swaps);
        s.r[G44_STATUS/4]|=G44_ALL_B;
        assert(!g44_open(&board,&io,d,1024,128,50000000,8,100));
        assert(!g44_step(&board,&p,draft,p.m-1,output,&found,&m));
        assert(found==p.m && output[found-1]==100+p.m && board.position==p.m && board.bank==1);
        assert(m.cycles==(UINT64_C(1)<<32)+900 && m.counters[2][0]==321);
        assert(s.starts==(p.m>1?2u:1u) && s.swaps==1);
        for(unsigned i=0;i<3;i++) draft[i]=900+i;
        assert(!g44_step(&board,&p,draft,p.m-1,output,&found,&m));
        assert(found==1 && board.position==p.m+1 && board.bank==0);
        const unsigned swaps=s.swaps, starts=s.starts;
        for(unsigned bad=STALE;bad<=REPLAY_MISMATCH;bad++){
            if(p.m==1 && bad==REPLAY_MISMATCH) continue;
            s.inject=(enum injection)bad;
            assert(g44_step(&board,&p,draft,p.m-1,output,&found,&m));
            assert(found==0 && board.position==p.m+1 && board.bank==0 && s.swaps==swaps);
        }
        assert(s.cancels==1 && s.starts>starts);
        printf("ABI32 M=%u FP16=%u wrap, trial/replay, late B, error and stale epoch PASS\n",p.m,!!(p.flags&2u));
    }
    return 0;
}
