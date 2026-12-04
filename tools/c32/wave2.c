
#define main c32_unused_frozen_fixture_main
#include "vc_golden.c"
#undef main

static uint32_t sum_dot(const uint32_t *a,const uint32_t *b,unsigned n)
{
    uint32_t result=0;
    for (unsigned i=0;i<n;i+=16) result=add(result,dot(a+i,b+i));
    return result;
}

void c32_norm(const uint32_t *x,const uint32_t *w,unsigned rows,unsigned n,
              unsigned unit,uint32_t qgain,uint32_t *out)
{
    for (unsigned r=0;r<rows;++r) {
        uint32_t v=sum_dot(x+r*n,x+r*n,n);
        if (!unit) v=mul(v,bits(1.0f/(float)n));
        const uint32_t inv=sfu(1,add(v,bits(1e-6f)));
        for (unsigned i=0;i<n;++i) {
            uint32_t z=mul(x[r*n+i],inv);
            if (w) z=mul(z,w[i]);
            if (qgain!=UINT32_C(0x3f800000)) z=mul(z,qgain);
            out[r*n+i]=z;
        }
    }
}

void c32_conv(const uint32_t *x,const uint32_t *w,unsigned n,uint32_t *out)
{
    for(unsigned i=0;i<n;++i) {
        uint32_t v=mul(x[4*i],w[4*i]);
        for(unsigned j=1;j<4;++j) v=add(v,mul(x[4*i+j],w[4*i+j]));
        out[i]=sfu(5,v);
    }
}

void c32_gate(const uint32_t *x,const uint32_t *w,unsigned n,unsigned fn,uint32_t *out)
{
    for(unsigned i=0;i<n;++i) out[i]=mul(sfu(fn,x[i]),w[i]);
}

void c32_dn_heads(const uint32_t *prior,const uint32_t *q,const uint32_t *k,
                  const uint32_t *v,const uint32_t *a,const uint32_t *b,unsigned heads,
                  uint32_t *state,uint32_t *out)
{
    const unsigned n=128;
    for (unsigned h=0;h<heads;++h)
        for (unsigned r=0;r<n;++r) {
            const uint32_t *s=prior+(h*n+r)*n;
            const uint32_t *kk=k+h*n,*qq=q+h*n;
            uint32_t *next=state+(h*n+r)*n;
            const uint32_t d=mul(b[h],sub(v[h*n+r],mul(a[h],sum_dot(s,kk,n))));
            for (unsigned i=0;i<n;++i) next[i]=add(mul(a[h],s[i]),mul(d,kk[i]));
            out[h*n+r]=sum_dot(next,qq,n);
        }
}

/* One logical Wave2 online-softmax recurrence for each query head.
 * Input K/V are current, chronological dequantized KV8 rows. */
void c32_attention(const uint32_t *q,const uint32_t *k,const uint32_t *v,
                   unsigned d,unsigned qheads,unsigned kvheads,unsigned len,uint32_t *out)
{
    for (unsigned h=0;h<qheads;++h) {
        const unsigned kh=h/(qheads/kvheads);
        uint32_t m=UINT32_C(0xff800000), total=0;
        uint32_t *mix=out+h*d;
        for (unsigned i=0;i<d;++i) mix[i]=0;
        for (unsigned t=0;t<len;++t) {
            const size_t at=((size_t)t*kvheads+kh)*d;
            const uint32_t score=mul(sum_dot(q+h*d,k+at,d),bits(0.0625f));
            const uint32_t next=maxf(m,score);
            const uint32_t pa=sfu(0,sub(m,next)), pb=sfu(0,sub(score,next));
            total=add(mul(total,pa),pb);
            for (unsigned i=0;i<d;++i) mix[i]=add(mul(mix[i],pa),mul(v[at+i],pb));
            m=next;
        }
        const uint32_t inverse=sfu(2,total);
        for (unsigned i=0;i<d;++i) mix[i]=mul(mix[i],inverse);
    }
}
