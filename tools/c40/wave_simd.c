/* Use the other Wave2 entry points unchanged. */
#define c32_dn_heads c40_ordered_dn_heads
#include "../c32/wave2.c"
#undef c32_dn_heads

static uint32_t striped_dot(const uint32_t *x,const uint32_t *y)
{
    uint32_t lane[16]={0}, one[16];
    for(unsigned j=0;j<16;++j) one[j]=UINT32_C(0x3f800000);
    for(unsigned k=0;k<128;k+=16)
        for(unsigned j=0;j<16;++j) lane[j]=add(mul(x[k+j],y[k+j]),lane[j]);
    return dot(lane,one);
}

void c32_dn_heads(const uint32_t *prior,const uint32_t *q,const uint32_t *k,
                  const uint32_t *v,const uint32_t *a,const uint32_t *b,unsigned heads,
                  uint32_t *state,uint32_t *out)
{
    const unsigned n=128;
    for(unsigned h=0;h<heads;++h)
        for(unsigned r=0;r<n;++r) {
            const uint32_t *s=prior+(h*n+r)*n, *kk=k+h*n, *qq=q+h*n;
            uint32_t *next=state+(h*n+r)*n;
            const uint32_t d=mul(b[h],sub(v[h*n+r],mul(a[h],striped_dot(s,kk))));
            for(unsigned i=0;i<n;++i) next[i]=add(mul(a[h],s[i]),mul(d,kk[i]));
            out[h*n+r]=striped_dot(next,qq);
        }
}
