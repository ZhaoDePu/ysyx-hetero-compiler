#include "../../runtime/gen3_v32/adaptive.h"

#include <assert.h>
#include <stdio.h>

static void step23_probe(void)
{
    const double m1=1000/7.896, m2=1000/5.294;
    struct mtp_control c={0};
    unsigned starts=0;
    for(unsigned pos=318;pos<341;pos++){
        const int spec=mtp_choose(&c,2048,pos);
        if(spec) starts++;
        mtp_observe(&c,2048,pos,spec,1,spec?m2:m1);
    }
    assert(starts==1 && c.probe_at==383 && c.switches==2);
    printf("PASS Step23 replay of measured cost anchors M1 %.3f ms M2 %.3f ms, C50 probes %u/23 (C49 board 3/23)\n",
           m1,m2,starts);
}

int main(void)
{
    step23_probe();
    struct mtp_control c={.p6a=1};
    assert(mtp_pos_cost(&c)==0.04719);
    assert(mtp_tau_prior(&c,2048,1138)<1.61);
    assert(!mtp_choose(&c,2048,318));
    mtp_observe(&c,2048,318,0,1,100.3);
    assert(mtp_m1_ms(&c,2048,319)>100.34 && mtp_m1_ms(&c,2048,319)<100.35);
    assert(mtp_choose(&c,2048,319));
    mtp_observe(&c,2048,319,1,1,130);
    assert(!mtp_choose(&c,2048,320));
    assert(mtp_choose(&c,2048,383) && c.probing);
    mtp_observe(&c,2048,383,1,2,120);
    assert(mtp_choose(&c,2048,395) && c.probing);
    mtp_observe(&c,2048,395,1,2,120);
    assert(mtp_choose(&c,2048,397) && !c.probing);
    puts("PASS P6 slope, deep stop, two profitable probes restore M2");
    return 0;
}
