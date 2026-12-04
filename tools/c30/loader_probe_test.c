#include "loader_core.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static void set_frame(uint8_t *dst,uint32_t bits,uint16_t id)
{
    for (unsigned i=0;i<4;i++) dst[i]=(uint8_t)(bits>>(8*i));
    dst[4]=(uint8_t)id;
    dst[5]=(uint8_t)(id>>8);
}

int main(void)
{
    enum c30_profile p=C30_AUTO;
    struct c30_metrics m;
    uint64_t last=0;
    uint32_t hz,token=99,score=0;
    uint8_t frame[256]={0};

    assert(!c30_identify(C30_MAGIC,C30_ABI,255,C30_GEOM,C30_AUTO,&p) && p==C30_P2C);
    assert(!c30_identify(C30_MAGIC,C30_ABI,63,C30_GEOM,C30_AUTO,&p) && p==C30_P2B);
    assert(c30_identify(C30_MAGIC,C30_ABI,63,C30_GEOM,C30_P2C,&p));
    assert(c30_identify(C30_MAGIC,C30_ABI,127,C30_GEOM,C30_AUTO,&p));
    assert(c30_identify(C30_MAGIC+1,C30_ABI,255,C30_GEOM,C30_AUTO,&p));
    assert(c30_identify(C30_MAGIC,C30_ABI+1,255,C30_GEOM,C30_AUTO,&p));
    assert(!c30_identify(C30_MAGIC,C30_ABI,255,C30_GEOM+1,C30_AUTO,&p) && p==C30_P2C);
    assert(!c30_window_limit(C30_DDR_BASE,64,&last) && last==C30_DDR_BASE+63);
    assert(!c30_window_limit(C30_DDR_BASE,C30_DDR_SIZE,&last) &&
           last==C30_DDR_BASE+C30_DDR_SIZE-1);
    assert(c30_window_limit(C30_DDR_BASE,0,&last));
    assert(c30_window_limit(C30_DDR_BASE+1,64,&last));
    assert(c30_window_limit(C30_DDR_BASE,C30_DDR_SIZE+64,&last));
    assert(c30_window_limit(C30_DDR_BASE-64,64,&last));
    assert(c30_window_limit(C30_DDR_BASE,UINT64_MAX,&last));

    assert(!c30_clock_hz("145",&hz) && hz==145000000u);
    assert(!c30_measure(hz,145000,1,145000,0,&m));
    assert(m.milliseconds==1. && m.tokens_per_second==1000.);
    assert(!c30_clock_hz("149.976",&hz) && hz==149976000u);
    assert(!c30_measure(hz,149976,1,0,0,&m));
    assert(m.milliseconds==1. && m.tokens_per_second==1000.);
    assert(!c30_clock_hz("150",&hz) && hz==150000000u);
    assert(!c30_clock_hz("166.665",&hz) && hz==166665000u);
    assert(!c30_measure(hz,166665,1,1666650,333330,&m));
    assert(m.milliseconds==1. && m.tokens_per_second==1000.);
    assert(m.read_gbps>1.66664 && m.read_gbps<1.66666);
    assert(m.write_gbps>0.33332 && m.write_gbps<0.33334);
    assert(!c30_clock_hz("200",&hz) && hz==200000000u);
    assert(c30_clock_hz("166.666",&hz));
    assert(c30_measure(hz,0,1,1,1,&m));

    assert(!c30_completion(2,1,10));
    assert(!c30_completion(2,1,20));
    assert(!c30_completion(2,2,11));
    assert(c30_completion(2,2,10)==1);
    assert(c30_completion(2,2,14)<0);
    assert(c30_completion(2,2,26)<0);
    assert(c30_completion(2,3,10)<0);
    assert(c30_completion(0,0,10)<0);

    set_frame(frame,0x3f800000u,15);
    set_frame(frame+64,0x40000000u,7);
    set_frame(frame+128,0x7fc00000u,0);
    set_frame(frame+192,0x40000000u,2);
    assert(c30_next_token(2,1,10,frame,&token,&score) && token==99);
    assert(c30_next_token(2,2,14,frame,&token,&score) && token==99);
    assert(!c30_next_token(2,2,10,frame,&token,&score) && token==65543u && score==0x40000000u);
    memset(frame,0xff,sizeof(frame));
    assert(c30_next_token(2,2,10,frame,&token,&score));
    puts("C30_LOADER_CONTRACT_PASS profile_mpu_clock_epoch_top1");
    return 0;
}
