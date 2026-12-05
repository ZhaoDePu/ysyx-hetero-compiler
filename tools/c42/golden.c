#include "golden.h"

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "../c25/scalemac.h"

enum { G=64, MAX_K=6144 };

static float f32(uint32_t u)
{
    float f;
    memcpy(&f,&u,sizeof f);
    return f;
}

static uint32_t word(float f)
{
    uint32_t u;
    memcpy(&u,&f,sizeof u);
    return (u&0x7fffffffu)>0x7f800000u ? 0x7fc00000u : u;
}

static uint32_t add(uint32_t a,uint32_t b) { return word(f32(a)+f32(b)); }
static uint32_t mul(uint32_t a,uint32_t b) { return word(f32(a)*f32(b)); }

static unsigned u16(const uint8_t *p)
{
    return p[0] | (unsigned)p[1]<<8;
}

static int32_t q16(float x)
{
    const double y=round((double)x*65536.0);
    return y<-2147483584.0 ? -2147483584 : y>2147483584.0 ? 2147483584 : (int32_t)y;
}

int gen3_quant64(const uint32_t input[64],int8_t a8[64],uint16_t *scale)
{
    int32_t q[G];
    unsigned peak=0;
    for(unsigned i=0;i<G;++i) {
        const float x=f32(input[i]);
        if(!isfinite(x)) return -1;
        q[i]=q16(x);
        const unsigned absq=(unsigned)(q[i]<0 ? -q[i]:q[i]);
        if(absq>peak) peak=absq;
    }
    unsigned step=(peak+63u)/127u;
    if(!step) step=1;
    for(unsigned i=0;i<G;++i) {
        const unsigned absq=(unsigned)(q[i]<0 ? -q[i]:q[i]);
        const unsigned mag=(absq+step/2u)/step;
        const int v=(int)(mag>127u?127u:mag);
        a8[i]=(int8_t)(q[i]<0?-v:v);
    }
    if(step<4) *scale=(uint16_t)(step<<8);
    else {
        const half_scale h=activation_scale(step);
        *scale=(uint16_t)(((unsigned)(h.exp+15)<<10)|((h.mant>>4)&1023u));
    }
    return 0;
}

int gen3_tc_w4(const uint8_t *w,const uint8_t *meta,unsigned n,unsigned k,
               unsigned m,const float *x,int32_t *out,uint64_t audit[3])
{
    if(!w||!meta||!x||!out||!audit||!n||n%16||!k||k>MAX_K||k%256||
       !m||m>4) return -1;
    const unsigned groups=k/G;
    int8_t act[4][MAX_K];
    int sum[4][MAX_K/G];
    half_scale asc[4][MAX_K/G];
    for(unsigned a=0;a<m;++a) for(unsigned g=0;g<groups;++g) {
        uint32_t bits[G];
        uint16_t scale;
        memcpy(bits,x+(size_t)a*k+g*G,sizeof bits);
        int8_t *codes=act[a]+g*G;
        if(gen3_quant64(bits,codes,&scale)) return -1;
        asc[a][g]=half_decode(scale);
        int total=0;
        for(unsigned j=0;j<G;++j) total+=codes[j];
        sum[a][g]=total;
    }
    audit[0]=audit[1]=audit[2]=0;
    for(unsigned col=0;col<n;col+=16) {
        int64_t acc[4][16]={{0}},abs_sum[4][16]={{0}};
        for(unsigned g=0;g<groups;++g) {
            const size_t idx=(size_t)(col/16)*groups+g;
            const uint8_t *block=w+idx*512,*gm=meta+idx*40;
            for(unsigned i=0;i<16;++i) {
                const unsigned bits=u16(gm+2*i);
                if(bits>=0x7c00u) return -1;
                const half_scale ws=half_decode(bits);
                const int zp=(gm[32+i/2]>>(4*(i&1)))&15;
                for(unsigned a=0;a<m;++a) {
                    const int8_t *ar=act[a]+g*G;
                    int dot=-zp*sum[a][g];
                    for(unsigned j=0;j<G;++j) {
                        const unsigned byte=block[(j/4)*32+i*2+(j%4)/2];
                        dot+=(int)((byte>>(4*(j&1)))&15)*ar[j];
                    }
                    const int64_t term=scale_term(dot,asc[a][g],ws,0);
                    abs_sum[a][i]+=term<0?-term:term;
                    const int64_t total=acc[a][i]+term;
                    const uint64_t mag=(uint64_t)(total<0?-total:total);
                    if(mag>audit[0]) audit[0]=mag;
                    acc[a][i]=acc48(total);
                    audit[1]+=(acc[a][i]!=total);
                }
            }
        }
        for(unsigned a=0;a<m;++a) for(unsigned i=0;i<16;++i) {
            const int64_t v=acc[a][i];
            if((uint64_t)abs_sum[a][i]>audit[2]) audit[2]=(uint64_t)abs_sum[a][i];
            out[(size_t)a*n+col+i]=v<INT32_MIN?INT32_MIN:v>INT32_MAX?INT32_MAX:(int32_t)v;
        }
    }
    return 0;
}

uint32_t gen3_residual(uint32_t a,uint32_t b) { return add(a,b); }

static uint32_t dot16(const uint32_t *a,const uint32_t *b)
{
    uint32_t p[16];
    for(unsigned i=0;i<16;++i) p[i]=mul(a[i],b[i]);
    for(unsigned n=16;n>1;n/=2) for(unsigned i=0;i<n/2;++i) p[i]=add(p[2*i],p[2*i+1]);
    return p[0];
}

uint32_t gen3_sumsq(const uint32_t *input,unsigned count)
{
    uint32_t sum=0;
    for(unsigned i=0;i<count;i+=16) {
        uint32_t tail[16]={0};
        const uint32_t *block=input+i;
        if(count-i<16) {memcpy(tail,block,(count-i)*sizeof *block);block=tail;}
        sum=add(sum,dot16(block,block));
    }
    return sum;
}

unsigned gen3_topk(const uint32_t *scores,unsigned n,unsigned keep,uint32_t *ids)
{
    unsigned count=0;
    if(!keep||keep>16) return 0;
    for(unsigned i=0;i<n;++i) {
        const float v=f32(scores[i]);
        if(isnan(v)) continue;
        unsigned at=0;
        while(at<count && f32(scores[ids[at]])>=v) ++at;
        if(at==keep) continue;
        if(count<keep) ++count;
        for(unsigned j=count-1;j>at;--j) ids[j]=ids[j-1];
        ids[at]=i;
    }
    return count;
}

static uint32_t dot128(const uint32_t *a,const uint32_t *b)
{
    uint32_t sum=0;
    for(unsigned i=0;i<128;i+=16) sum=add(sum,dot16(a+i,b+i));
    return sum;
}

int gen3_dne_row(const uint32_t old[128],const uint32_t *key,const uint32_t *query,
                 const uint32_t *value,const uint32_t *alpha,const uint32_t *beta,
                 unsigned m,unsigned prefix,int state_zero,int commit,
                 uint32_t out[128],uint32_t *o)
{
    if(!m||m>4||prefix>m||(!old&&!state_zero)) return -1;
    uint32_t row[128]={0}, confirmed[128];
    if(!state_zero) memcpy(row,old,sizeof row);
    for(unsigned t=0;t<m;++t) {
        const uint32_t *k=key+t*128,*q=query+t*128;
        const uint32_t dot=dot128(row,k);
        const uint32_t diff=add(value[t],mul(alpha[t],dot)^UINT32_C(0x80000000));
        const uint32_t d=mul(beta[t],diff);
        for(unsigned i=0;i<128;++i) row[i]=add(mul(row[i],alpha[t]),mul(k[i],d));
        o[t]=dot128(row,q);
        if(t+1==prefix) memcpy(confirmed,row,sizeof row);
    }
    if(commit&&prefix) memcpy(out,confirmed,sizeof confirmed);
    return 0;
}
