#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "scalemac.h"

typedef struct {
    int8_t code[INTER];
    int sum[INTER/32];
    half_scale scale[INTER/32];
} activation;

static void a8(activation *a,const int32_t *src,unsigned n,unsigned group)
{
    for (unsigned first=0;first<n;first+=group) {
        int8_t *code=a->code+first;
        const unsigned g=first/group;
        a->scale[g]=activation_scale((unsigned)p22_quant(src+first,code,group));
        int s=0;
        for (unsigned i=0;i<group;++i) s+=code[i];
        a->sum[g]=s;
    }
}

static int32_t full_q16(int64_t x)
{
    return x < INT32_MIN ? INT32_MIN : x > INT32_MAX ? INT32_MAX : (int32_t)x;
}

static int unpack_nibble(unsigned code,int mx)
{
    static const int w[16]={0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
    return mx ? w[code] : (int)code;
}

static int dot4(const uint8_t *w,const int8_t *a,unsigned group,int mx)
{
#if defined(__AVX2__)
    const __m128i mask=_mm_set1_epi8(15);
    const __m256i ones=_mm256_set1_epi16(1);
    const __m256i book=_mm256_setr_epi8(16,17,18,19,20,22,24,28,16,15,14,13,12,10,8,4,
                                      16,17,18,19,20,22,24,28,16,15,14,13,12,10,8,4);
    __m256i acc=_mm256_setzero_si256();
    for (unsigned i=0;i<group;i+=32) {
        const __m128i p=_mm_loadu_si128((const __m128i *)(w+i/2));
        const __m128i lo=_mm_and_si128(p,mask),hi=_mm_and_si128(_mm_srli_epi16(p,4),mask);
        __m256i codes=_mm256_set_m128i(_mm_unpackhi_epi8(lo,hi),_mm_unpacklo_epi8(lo,hi));
        if (mx) codes=_mm256_shuffle_epi8(book,codes);
        const __m256i act=_mm256_loadu_si256((const __m256i *)(a+i));
        acc=_mm256_add_epi32(acc,_mm256_madd_epi16(_mm256_maddubs_epi16(codes,act),ones));
    }
    int row[8];
    _mm256_storeu_si256((__m256i *)row,acc);
    int result=0;
    for (unsigned i=0;i<8;++i) result+=row[i];
    return result;
#else
    int result=0;
    for (unsigned i=0;i<group;++i)
        result+=(unpack_nibble((w[i/2]>>(4*(i%2)))&15,mx)+16*mx)*a[i];
    return result;
#endif
}

static void project(const mat *w,const activation *a,int32_t *out,int residual_delta)
{
    const unsigned stride=w->group/2;
    const int mx=w->fmt==2;
    for (unsigned first=0;first<w->rows;first+=P22_MAX_TILE) {
        const unsigned left=w->rows-first, count=left<P22_MAX_TILE ? left : P22_MAX_TILE;
        int64_t acc[P22_MAX_TILE]={0};
        for (unsigned g=0;g<w->cols/w->group;++g) {
            const size_t at=(size_t)g*w->rows+first;
            const uint8_t *codes=w->packed+at*stride;
            const uint8_t *scale=w->scale+at*(mx ? 1 : 2);
            const int8_t *act=a->code+g*w->group;
            for (unsigned i=0;i<count;++i) {
                const half_scale s=mx ? (half_scale){16384,(int)scale[i]-127} :
                                   half_decode(scale[i*2]|(unsigned)scale[i*2+1]<<8);
                const int zp=mx ? 16 : w->zero[at+i];
                const int dot=dot4(codes+i*stride,act,w->group,mx)-zp*a->sum[g];
                acc[i]=acc48(acc[i]+scale_term(dot,a->scale[g],s,mx));
            }
        }
        for (unsigned i=0;i<count;++i) {
            const unsigned row=first+i;
            const int64_t v=acc[i]+(w->bias ? s32(w->bias+4u*row) : 0);
            out[row]=residual_delta ? full_q16(v) : p21a_clamp(v);
        }
    }
}

static void embed(const mat *w,unsigned token,int32_t *out)
{
    const int mx=w->fmt==2;
    for (unsigned g=0;g<HIDDEN/w->group;++g) {
        const size_t at=(size_t)g*w->rows+token;
        const uint8_t *p=w->packed+at*w->group/2;
        const half_scale s=mx ? (half_scale){16384,(int)w->scale[at]-127} :
                           half_decode(w->scale[2*at]|(unsigned)w->scale[2*at+1]<<8);
        for (unsigned i=0;i<w->group;++i) {
            const int code=unpack_nibble((p[i/2]>>(4*(i%2)))&15,mx)-(mx ? 0 : w->zero[at]);
            out[g*w->group+i]=p21a_clamp(scale_term(code,(half_scale){16384,0},s,mx));
        }
    }
}
