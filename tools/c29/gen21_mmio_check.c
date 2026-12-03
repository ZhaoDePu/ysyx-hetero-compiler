#include "gen21.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static void put(uint8_t d[32],unsigned offset,unsigned width,unsigned v)
{
    for (unsigned i=0;i<width;i++)
        d[(offset+i)/8]|=(uint8_t)(((v>>i)&1u)<<((offset+i)%8));
}

int main(void)
{
    uint8_t d[32]={0},line[64],a[64],b[64];
    g21_job j;
    g21_result r;
    put(d,0,22,0x04000);put(d,22,22,0x0c0000);put(d,44,22,0x080000);
    put(d,66,22,0x100000);put(d,88,22,0x1e0000);put(d,110,5,1);
    put(d,115,1,1);put(d,116,2,1);put(d,118,3,2);put(d,121,3,2);
    assert(!g21_decode(d,&j) && !j.extended && j.credits==1 && j.groups==1 && j.lines[4]==3);
    put(d,159,1,1);assert(g21_decode(d,&j));
    put(d,158,1,1);put(d,160,1,1);put(d,161,2,3);put(d,163,10,7);
    put(d,173,12,3);put(d,185,12,8);put(d,197,12,8);put(d,209,12,8);
    assert(!g21_decode(d,&j) && j.credits==4 && j.groups==8 && j.lines[2]==8 && j.lines[4]==2);
    put(d,221,1,1);assert(g21_decode(d,&j));
    for (unsigned i=0;i<64;i++) line[i]=(uint8_t)(i*3+1);
    g21_unpack_dense(line,a,b);
    assert(!memcmp(a,line,32) && !memcmp(b,line+32,32));
    for(unsigned i=32;i<64;i++) assert(a[i]==0 && b[i]==0);
    assert(g21_out_s32(INT64_C(2147483648))==INT32_MAX);
    assert(g21_out_s32(-INT64_C(2147483649))==INT32_MIN);

    g21_start(&r,5);
    assert(g21_offer(&r,4,18)==-1);
    assert(g21_offer(&r,5,19)==1 && r.valid && r.data==19);
    assert(g21_offer(&r,5,20)==0 && r.seq==1);
    g21_ack_epoch(&r,4); assert(g21_ack_seq(&r,1)==-1 && r.valid);
    g21_ack_epoch(&r,5); assert(g21_ack_seq(&r,1)==0 && !r.valid);
    assert(g21_offer(&r,5,20)==1 && r.seq==2);
    g21_ack_epoch(&r,5); assert(g21_ack_seq(&r,1)==-1);
    g21_ack_epoch(&r,5); assert(g21_ack_seq(&r,2)==0 && !r.valid);
    g21_start(&r,6);
    assert(g21_ack_seq(&r,2)==-1 && g21_offer(&r,6,21)==1 && r.seq==1);
    puts("C29_GEN21_ABI_PASS dense=1 legacy=1 ext=1 epoch=1 ack=1");
    return 0;
}
