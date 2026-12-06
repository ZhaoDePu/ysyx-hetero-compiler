#define _POSIX_C_SOURCE 200809L
#include <time.h>
#include "../../runtime/gen3_v32/draft.h"
#define main legacy_selftest
#include "../../runtime/gen3_v32/selftest.c"
#undef main

static void transaction(struct g3_program *const p[5],unsigned k,enum injection error,int capability)
{
    struct sim s={0};
    struct g44_mail mail;
    struct g44_board b;
    const struct g44_span spans[G44_REGIONS]={
        {0x100000000u,4096},{0x101000000u,4096},{0x102000000u,4096},
        {0x104000000u,21000000},{0x106000000u,21000000},
        {0x108000000u,900000},{0x109000000u,900000},{0,0}};
    s.r[G44_MAGIC/4]=G3_MAGIC;
    s.r[G44_VERSION/4]=G44_ABI;
    s.r[G44_CAPS/4]=capability?0xfff:0xc3f;
    s.r[G44_STATUS/4]=G44_IDLE|G44_ALL_B;
    s.r[G44_EPOCH/4]=0xff;
    s.inject=error;
    const struct g44_io api={&s,read32,write32,tick,stage};
    assert(!g44_open(&b,&api,spans,1024,128,50000000,12,100));
    uint32_t draft[]={101,102,103},out[4];
    unsigned delivered,replays;
    if(k<4) draft[k-1]+=10;
    const int status=g44_optimistic(&b,p,draft,3,out,&delivered,&replays,&mail);
    if(error!=OK || !capability){
        assert(status && !s.swaps && !b.position && !delivered);
        if(!capability) assert(!s.starts);
        return;
    }
    assert(!status && s.starts==1+(k<4) && s.swaps==1 && b.position==k &&
           delivered==k && replays==(k<4));
    for(unsigned i=0;i<k;i++) assert(out[i]==101+i);
    assert(mail.cycles==((UINT64_C(1)<<32)+900)*s.starts);
}

int main(int argc,char **argv)
{
    assert(argc==5);
    uint8_t bytes[4][16384];
    struct g3_program decoded[4],*plans[5]={0};
    for(unsigned i=1;i<=4;i++){
        assert(!g44_parse(&decoded[i-1],bytes[i-1],load(argv[i],bytes[i-1]),0xfff));
        plans[i]=&decoded[i-1];
    }
    for(unsigned k=1;k<=4;k++) transaction(plans,k,OK,1);
    transaction(plans,4,STALE,1);
    transaction(plans,4,LATE_B,1);
    transaction(plans,4,ERROR,1);
    transaction(plans,4,BAD_PREFIX,1);
    transaction(plans,4,OK,0);
    uint32_t draft[3],h[]={1,2,3,4,5,1,2,3};
    assert(draft_ngram(h,7,3,draft,2)==2 && draft[0]==4 && draft[1]==5);
    assert(draft_ngram(h,7,2000,draft,2)==0);
    h[3]=248044;
    assert(draft_ngram(h,7,3,draft,2)==0);
    uint32_t long_h[2048];
    for(unsigned i=0;i<2048;i++) long_h[i]=i;
    struct timespec a,b;
    volatile unsigned sum=0;
    assert(!clock_gettime(CLOCK_MONOTONIC,&a));
    for(unsigned i=0;i<20000;i++) sum+=draft_ngram(long_h,2048,4000+i,draft,3);
    assert(!clock_gettime(CLOCK_MONOTONIC,&b));
    assert(!sum);
    double ms=(b.tv_sec-a.tv_sec)*1000.0+(b.tv_nsec-a.tv_nsec)/1e6;
    printf("PASS shadow, exact K replay, stale epoch, late B, fault, wrong prefix, cap gate. Ngram 2048 miss %.3f us\n",ms/20);
    return 0;
}
