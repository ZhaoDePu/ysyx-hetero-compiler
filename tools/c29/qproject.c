/* INT8/G128 uses the same ScaleMAC and A8 arithmetic as the C26 formats. */
#include "../c26/reference.c"

static inline int i8dot(const int8_t *w,const int8_t *a)
{
#if defined(__AVX2__)
    __m256i sum=_mm256_setzero_si256();
    for (unsigned j=0;j<128;j+=16) {
        __m256i aa=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(a+j)));
        __m256i bb=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w+j)));
        sum=_mm256_add_epi32(sum,_mm256_madd_epi16(aa,bb));
    }
    int v[8], result=0;
    _mm256_storeu_si256((__m256i *)v,sum);
    for (unsigned j=0;j<8;j++) result+=v[j];
    return result;
#else
    int result=0;
    for (unsigned j=0;j<128;j++) result+=w[j]*a[j];
    return result;
#endif
}

void c29_project_i8(const int8_t *w,const uint8_t *s,unsigned rows,unsigned cols,const float *x,float *y)
{
    int32_t q[INTER];
    activation a;
    if (!cols || cols>INTER || cols%128) return;
    for (unsigned i=0;i<cols;i++) {
        const double v=round((double)x[i]*65536);
        q[i]=v<-2147483584.0 ? -2147483584 : v>2147483584.0 ? 2147483584 : (int32_t)v;
    }
    a8(&a,q,cols,128);
    for (unsigned from=0;from<rows;from+=64) {
        unsigned count=rows-from<64 ? rows-from : 64;
        int64_t acc[64]={0};
        for (unsigned g=0;g<cols/128;g++) {
            const int8_t *act=a.code+128*g;
            size_t at=(size_t)g*rows+from;
            for (unsigned j=0;j<count;j++) {
                size_t row=at+j;
                const half_scale scale=half_decode(s[2*row]|(unsigned)s[2*row+1]<<8);
                int dot=i8dot(w+128*row,act);
                acc[j]=acc48(acc[j]+scale_term(dot,a.scale[g],scale,0));
            }
        }
        for (unsigned j=0;j<count;j++) y[from+j]=(float)full_q16(acc[j])*0x1p-16f;
    }
}

void c29_embed_i8(const int8_t *w,const uint8_t *s,unsigned rows,unsigned cols,unsigned tok,float *y)
{
    if (tok>=rows || cols%128) return;
    for (unsigned g=0;g<cols/128;g++) {
        size_t row=(size_t)g*rows+tok;
        half_scale weight=half_decode(s[row*2]|(unsigned)s[row*2+1]<<8);
        for(unsigned i=0;i<128;i++)
            y[g*128+i]=(float)full_q16(scale_term(w[row*128+i],(half_scale){16384,0},weight,0))*0x1p-16f;
    }
}

#include "stream_expand.h"

void c29_project_stream_w4(const uint8_t *w,const uint8_t *s,const uint8_t *zp,unsigned rows,unsigned cols,
                           const float *x,float *y)
{
    activation a;
    int32_t q[INTER];
    if (!cols || cols%64 || cols>INTER) return;
    for (unsigned i=0;i<cols;i++) {
        const double v=round((double)x[i]*65536);
        q[i]=v<-2147483584.0 ? -2147483584 : v>2147483584.0 ? 2147483584 : (int32_t)v;
    }
    a8(&a,q,cols,64);
    for (unsigned from=0;from<rows;from+=32) {
        unsigned count=rows-from<32 ? rows-from : 32;
        int64_t acc[32]={0};
        for (unsigned g=0;g<cols/64;g++) {
            int dot[32]={0};
            uint8_t dense[1024]={0},native[2048];
            size_t base=(size_t)g*rows+from;
            const int8_t *ac=a.code+g*64;
            for (unsigned i=0;i<count;i++) {
                const uint8_t *src=w+(base+i)*32;
                for (unsigned k4=0;k4<16;k4++) {
                    const size_t p=(i/16*16+k4)*32+(i%16)*2;
                    dense[p]=src[k4*2];
                    dense[p+1]=src[k4*2+1];
                }
            }
            c29_expand_lines(dense,native,32);
            for (unsigned i=0;i<count;i++) {
                int xdot=0;
                for (unsigned k4=0;k4<16;k4++) {
                    const size_t p=(i/16*16+k4)*64+(i%16)*2;
                    const unsigned b0=native[p],b1=native[p+1],j=k4*4;
                    xdot+=(int)(b0&15)*ac[j]+(int)(b0>>4)*ac[j+1]+
                          (int)(b1&15)*ac[j+2]+(int)(b1>>4)*ac[j+3];
                }
                dot[i]=xdot;
            }
            for (unsigned j=0;j<count;j++) {
                const size_t r=base+j;
                const half_scale sc=half_decode(s[2*r]|(unsigned)s[2*r+1]<<8);
                int v=dot[j]-zp[r]*a.sum[g];
                acc[j]=acc48(acc[j]+scale_term(v,a.scale[g],sc,0));
            }
        }
        for (unsigned j=0;j<count;j++) y[from+j]=(float)full_q16(acc[j])*0x1p-16f;
    }
}
