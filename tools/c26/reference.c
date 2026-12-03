#include <stdint.h>
#include <stddef.h>
#include <limits.h>
#include <math.h>
#include "p22_contract/p22_vc.h"

enum { INTER=6144 };
typedef struct {
    const uint8_t *packed,*scale,*bias,*zero;
    unsigned rows,cols,bits,fmt,group;
} mat;
#define s32(p) 0
#define p21a_clamp full_q16
#define HIDDEN (w->cols)
#include "model_math.inc"
#undef HIDDEN

void c26_project(const uint8_t *w,const uint8_t *s,const uint8_t *z,unsigned rows,unsigned cols,
                 unsigned fmt,unsigned group,const float *x,float *y)
{
    const mat m={w,s,NULL,z,rows,cols,4,fmt,group};
    int32_t q[INTER];
    activation a;
    for(unsigned i=0;i<cols;++i) {
        const double v=round((double)x[i]*65536);
        q[i]=v<-2147483584.0 ? -2147483584 : v>2147483584.0 ? 2147483584 : (int32_t)v;
    }
    a8(&a,q,cols,group);
    int32_t result[rows];
    project(&m,&a,result,1);
    for(unsigned i=0;i<rows;++i) y[i]=(float)result[i]*0x1p-16f;
}

void c26_embed(const uint8_t *w,const uint8_t *s,const uint8_t *z,unsigned rows,unsigned cols,
               unsigned fmt,unsigned group,unsigned token,float *y)
{
    const mat m={w,s,NULL,z,rows,cols,4,fmt,group};
    int32_t tmp[INTER];
    embed(&m,token,tmp);
    for(unsigned i=0;i<cols;++i) y[i]=(float)tmp[i]*0x1p-16f;
}

void c26_dn_row(float *row,const float *k,const float *q,float a,float b,float v,float *out)
{
    float mem=0, o=0;
    for(unsigned i=0;i<128;++i) {row[i]*=a; mem+=row[i]*k[i];}
    const float e=(v-mem)*b;
    for(unsigned i=0;i<128;++i) {row[i]+=e*k[i]; o+=row[i]*q[i];}
    *out=o;
}
