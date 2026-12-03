#define main wave4_fixture_main
#include "vc_golden.c"
#undef main

/* Direct FP32 row contract matching the Wave 2B reduction and rounding. */
void c26_dn(uint32_t *s,const uint32_t *k,const uint32_t *q,
            uint32_t a,uint32_t b,uint32_t v,uint32_t *o)
{
    uint32_t m=0;
    for(unsigned j=0;j<8;++j) m=add(m,dot(s+16*j,k+16*j));
    const uint32_t d=mul(b,sub(v,mul(a,m)));
    *o=0;
    for(unsigned j=0;j<8;++j) {
        for(unsigned i=0;i<16;++i) {
            const unsigned n=j*16+i;
            s[n]=add(mul(a,s[n]),mul(d,k[n]));
        }
        *o=add(*o,dot(s+16*j,q+16*j));
    }
}

void c26_rope(const uint32_t *x,const uint32_t *y,const uint32_t *t,uint32_t *u,uint32_t *v)
{
    for(unsigned i=0;i<16;++i) {
        const uint32_t c=sfu(7,t[i]), s=sfu(6,t[i]);
        u[i]=sub(mul(x[i],c),mul(y[i],s));
        v[i]=add(mul(x[i],s),mul(y[i],c));
    }
}

void c26_vc_extension(unsigned mode,const uint32_t *in,uint32_t *out)
{
    for(unsigned i=0;i<16;++i) {
        if(mode==0) {
            const uint32_t x=add(in[i],in[16+i]);
            out[64+i]=sfu(0,mul(sfu(4,x),in[32+i]));
            out[80+i]=sfu(3,in[48+i]);
        } else if(mode==1) {
            uint32_t dot=mul(in[i],in[64+i]);
            for(unsigned j=1;j<4;++j) dot=add(dot,mul(in[16*j+i],in[64+16*j+i]));
            out[128+i]=sfu(5,dot);
        } else {
            out[32+i]=mul(in[i],in[16+i]);
        }
    }
}
