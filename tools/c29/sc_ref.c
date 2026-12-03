/* C29 semantics of group-local Scale-MAC and the stream of s48 values. */
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "p22_contract/p22_vc.h"
#include "scalemac.h"

enum { W4=1, MXFP4=2, INT8=0 };
static const int64_t max48=INT64_C(140737488355327);
static const int64_t min48=-INT64_C(140737488355328);

int64_t c29_load_s48(const uint8_t p[6])
{
    uint64_t b=0;
    for (unsigned i=0;i<6;++i)
        b|=(uint64_t)p[i]<<(8*i);
    return (int64_t)(b&((UINT64_C(1)<<47)-1))-(int64_t)(b&(UINT64_C(1)<<47));
}

void c29_store_s48(uint8_t p[6],int64_t b)
{
    for (unsigned i=0;i<6;++i)
        p[i]=(uint8_t)((uint64_t)b>>(8*i));
}

int64_t c29_acc_s48(int64_t a,int64_t b,int clipped)
{
    if (clipped)
        return b<0 ? min48 : max48;
    const int64_t sum=a+b;
    return sum<min48 ? min48 : sum>max48 ? max48 : sum;
}

int64_t c29_scale_s48(int dot,int mant,int distance,int *clip)
{
    const int64_t product=(int64_t)dot*mant;
    uint64_t mag=(uint64_t)(product<0 ? -product : product);
    *clip=0;
    if (distance>39)
        mag=0;
    else if(distance>0)
        mag=(mag+(UINT64_C(1)<<(distance-1)))>>distance;
    else if(distance<0) {
        const unsigned s=(unsigned)(-(int64_t)distance);
        const uint64_t limit=(uint64_t)(product<0 ? -min48 : max48);
        if (mag && (s>=48 || mag>(limit>>s))) {
            *clip=1;
            return product<0 ? min48 : max48;
        }
        if (mag)
            mag<<=s;
    }
    return product<0 ? -(int64_t)mag : (int64_t)mag;
}

float c29_scaled_fp32(int64_t acc)
{
    const int32_t v=acc<INT32_MIN ? INT32_MIN : acc>INT32_MAX ? INT32_MAX : (int32_t)acc;
    return (float)v*0x1p-16f;
}

void c29_reduce(const uint8_t *partials,const uint8_t *term_clipped,unsigned groups,float fp32[32])
{
    for (unsigned j=0;j<32;++j) {
        int64_t acc=0;
        for (unsigned g=0;g<groups;++g) {
            const size_t n=(size_t)g*32+j;
            acc=c29_acc_s48(acc,c29_load_s48(partials+6*n),term_clipped && term_clipped[n]);
        }
        fp32[j]=c29_scaled_fp32(acc);
    }
}

uint16_t c29_activation(const float *source,int8_t *out,unsigned n)
{
    int32_t src[128];
    if (!n || n>128)
        return UINT16_MAX;
    for (unsigned i=0;i<n;++i) {
        const double v=round((double)source[i]*65536);
        src[i]=v<-2147483584.0 ? -2147483584 : v>2147483584.0 ? 2147483584 : (int32_t)v;
    }
    const unsigned q16=(unsigned)p22_quant(src,out,n);
    const half_scale s=activation_scale(q16);
    return q16<4 ? (uint16_t)(q16<<8) :
                  (uint16_t)(((unsigned)(s.exp+15)<<10) | ((s.mant>>4)&1023u));
}

static int dot_term(const uint8_t *p,const int8_t *a,unsigned n,unsigned fmt,unsigned zp)
{
    static const int mx[16]={0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
    int y=0;
    for (unsigned k=0;k<n;++k) {
        const unsigned nibble=fmt==INT8 ? p[k] : (p[k/2]>>(4*(k&1)))&15;
        const int w=fmt==MXFP4 ? mx[nibble] : fmt==W4 ? (int)nibble-(int)zp :
                                                       (int)(nibble^128)-128;
        y+=w*a[k];
    }
    return y;
}

unsigned c29_partial(const uint8_t *packed,const uint16_t *scale,const uint8_t *zero,
                     const int8_t *a,uint16_t aq,unsigned fmt,unsigned n,
                     uint8_t out[192])
{
    unsigned nclip=0;
    const half_scale as=half_decode(aq);
    for (unsigned j=0;j<32;++j) {
        const unsigned mx=fmt==MXFP4;
        const half_scale ws=mx ? (half_scale){16384,(int)scale[j]-127} : half_decode(scale[j]);
        unsigned m=as.mant;
        int exponent=as.exp+ws.exp-(int)mx;
        if (!mx) {
            const unsigned raw=as.mant*ws.mant;
            const unsigned hi=raw>>29;
            m=(raw+(8192u<<hi))>>(14+hi);
            exponent+=(int)hi+(m>=32768);
            if (m>=32768)
                m=16384;
        }
        int clip=0;
        const int d=dot_term(packed+j*(fmt==INT8 ? n : n/2),a,n,fmt,zero[j]);
        const int64_t s=c29_scale_s48(d,(int)m,-2-exponent,&clip);
        c29_store_s48(out+j*6,s);
        nclip+=(unsigned)clip;
    }
    return nclip;
}
