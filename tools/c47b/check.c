#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#define main legacy_selftest
#include "../../runtime/gen3_v32/selftest.c"
#undef main

static void prefill(struct g3_program *plan,unsigned cap,enum injection inject)
{
    struct sim s={0};
    struct g44_board b;
    struct g44_mail mail;
    const struct g44_span spans[G44_REGIONS]={
        {0x100000000u,4096},{0x101000000u,4096},{0x102000000u,4096},
        {0x104000000u,21000000},{0x106000000u,21000000},
        {0x108000000u,900000},{0x109000000u,900000},{0,0}};
    const struct g44_io io={&s,read32,write32,tick,stage};
    const uint32_t known[]={13,222,90,198};
    uint32_t next=0;
    s.r[G44_MAGIC/4]=G3_MAGIC;
    s.r[G44_VERSION/4]=G44_ABI;
    s.r[G44_CAPS/4]=cap;
    s.r[G44_STATUS/4]=G44_IDLE|G44_ALL_B;
    s.r[G44_EPOCH/4]=0xff;
    s.inject=inject;
    assert(!g44_open(&b,&io,spans,1024,128,50000000,12,100));
    int status=g44_prefill(&b,plan,known,&next,&mail);
    if(inject!=OK || (plan->m>1 && !(cap&G44_CAP_MTP))){
        assert(status && !s.swaps && !b.position && !next);
        if(!(cap&G44_CAP_MTP)) assert(!s.starts);
        return;
    }
    assert(!status && s.starts==1 && s.swaps==1 && b.position==plan->m &&
           next==known[plan->m-1]+1 && b.next==next);
    assert(!memcmp(s.input,known,plan->m*sizeof(*known)));
    const unsigned cfg=s.r[G44_EPOCH/4];
    assert((cfg>>16&15u)==plan->m && (cfg>>24&15u)==(1u<<plan->m)-1u);
    if(plan->m>1){
        assert(plan->bytes[4]==2);
        for(unsigned i=0;i<plan->commands;i++){
            const uint8_t *record=plan->bytes+64+i*32;
            if(record[0]==2 || record[0]==4 || record[0]==6)
                assert(!(record[7]&0xf2u));
        }
    }
}

int main(int argc,char **argv)
{
    assert(argc==4);
    const unsigned caps=0xcbf,legacy=0xc3f;
    assert(g44_prefill_limit(0,caps)==4 && g44_prefill_limit(2,caps)==2);
    assert(g44_prefill_limit(0,legacy)==1 && g44_prefill_limit(4,legacy)==1);
    assert(g44_prefill_slots(4,7)==4 && g44_prefill_slots(4,3)==2 &&
           g44_prefill_slots(4,1)==1 && g44_prefill_slots(2,7)==2);
    for(unsigned i=1;i<=3;i++){
        uint8_t image[16384];
        struct g3_program plan;
        const size_t size=load(argv[i],image);
        assert(!g44_parse(&plan,image,size,caps));
        prefill(&plan,i==1?legacy:caps,OK);
        if(i!=1){
            prefill(&plan,legacy,OK);
            prefill(&plan,caps,LATE_B);
            prefill(&plan,caps,BAD_PREFIX);
            prefill(&plan,caps,ERROR);
        }
    }
    puts("PASS P4 fallback, P5 4/2/1, EPOCH_CFG, exact commit, stale prefix / late B / fault isolation");
    return 0;
}
