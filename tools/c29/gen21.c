#include "gen21.h"
#include <string.h>

static unsigned bits(const uint8_t d[32],unsigned first,unsigned width)
{
    unsigned out=0;
    for (unsigned i=0;i<width;i++) out|=((unsigned)(d[(first+i)/8]>>((first+i)%8))&1u)<<i;
    return out;
}

static int extent(unsigned base,unsigned stride,unsigned groups,unsigned lines)
{
    uint64_t end=(uint64_t)base+64u*((uint64_t)stride*(groups-1)+lines);
    return !(base&63)&&end<=UINT64_C(2097152);
}

int g21_decode(const uint8_t d[32],g21_job *j)
{
    const unsigned m=bits(d,110,5),fold=1u+bits(d,115,1),g_code=bits(d,116,2);
    const unsigned mode0=bits(d,118,3),mode1=bits(d,121,3);
    int has_tail=0;
    for (unsigned b=158;b<256;++b) has_tail|=bits(d,b,1);
    memset(j,0,sizeof(*j));
    j->extended=bits(d,158,1);
    if ((!j->extended && has_tail) || !m || m>16/fold || g_code>2 ||
        mode0==7 || mode1==7 || bits(d,138,10)>576 || bits(d,148,10)>512) return -1;
    for (unsigned b=221;b<256;b++) if (bits(d,b,1)) return -1;
    j->dense_b4=bits(d,159,1);
    j->out_s32=bits(d,160,1);
    j->credits=1+bits(d,161,2);
    j->groups=1+bits(d,163,10);
    if (j->dense_b4 && !((mode0==2 || mode0==3) && (mode1==2 || mode1==3))) return -1;
    if (j->groups>1 && (bits(d,138,10)||bits(d,148,10))) return -1;
    for (unsigned i=0;i<5;i++) j->base[i]=bits(d,22*i,22);
    for (unsigned i=0;i<4;i++) j->stride[i]=bits(d,173+12*i,12);
    j->lines[0]=3;
    j->lines[1]=(8u<<g_code)/fold;
    j->lines[2]=j->lines[3]=(8u<<g_code)/(1+j->dense_b4);
    j->lines[4]=(j->out_s32 ? 2u:3u)*m;
    for (unsigned i=0;i<5;i++) {
        const unsigned group=i==4 ? 1 : j->groups;
        if (!extent(j->base[i],i==4 ? 0 : j->stride[i],group,j->lines[i])) return -1;
    }
    return 0;
}

int64_t g21_mac(int64_t acc,int32_t dot,int32_t mant,int distance,int pow2,unsigned *sticky)
{
    const int64_t limit=INT64_C(1)<<47;
    const int64_t product=(int64_t)dot*(pow2 ? 16384:mant);
    const unsigned neg=product<0;
    uint64_t a=(uint64_t)(neg ? -product:product);
    if (distance>0) {
        if (distance>39) a=0;
        else a=(a+(UINT64_C(1)<<(distance-1)))>>distance;
    } else if (distance<0 && a) {
        const unsigned n=(unsigned)(-(int64_t)distance);
        const uint64_t term_lim=(UINT64_C(1)<<48)-(neg==0);
        if (n>48 || a>(term_lim>>n)) {
            *sticky=1;
            return neg ? -limit:limit-1;
        }
        a<<=n;
    }
    acc+=neg ? -(int64_t)a : (int64_t)a;
    if (acc>=limit || acc<-limit) {
        *sticky=1;
        return acc>=limit ? limit-1:-limit;
    }
    return acc;
}

int32_t g21_out_s32(int64_t a)
{
    return a<INT32_MIN ? INT32_MIN : a>INT32_MAX ? INT32_MAX : (int32_t)a;
}

void g21_unpack_dense(const uint8_t line[64],uint8_t first[64],uint8_t second[64])
{
    memcpy(first,line,32);memset(first+32,0,32);
    memcpy(second,line+32,32);memset(second+32,0,32);
}

void g21_start(g21_result *m,uint32_t epoch)
{
    memset(m,0,sizeof(*m));
    m->epoch=epoch;
    m->next=1;
}

int g21_offer(g21_result *m,uint32_t epoch,uint32_t data)
{
    if (epoch!=m->epoch || !m->next) return -1;
    if (m->valid) return 0;
    m->data=data;
    m->seq=m->next++;
    m->valid=1;
    return 1;
}

void g21_ack_epoch(g21_result *m,uint32_t tag)
{
    m->ack_epoch=tag;
    m->armed=1;
}

int g21_ack_seq(g21_result *m,uint32_t seq)
{
    if (!m->armed) return -1;
    m->armed=0;
    if (!m->valid || m->ack_epoch!=m->epoch || seq!=m->seq) return -1;
    m->valid=0;
    return 0;
}
