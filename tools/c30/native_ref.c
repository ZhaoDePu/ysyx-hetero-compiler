/* Independent simulator input traversal for native Gen2.1 B0/B1 records. */
#include "../c26/reference.c"

static inline unsigned code(const uint8_t *p,unsigned g,unsigned row,unsigned k)
{
    size_t off=(size_t)(row/16)*g*8+(k/4)*32+(row%16)*2+(k%4)/2;
    return (p[off]>>(4*(k&1)))&15;
}

static half_scale scale_for(const uint8_t *rec,unsigned g,unsigned row,int mx)
{
    const uint8_t *s=rec+g*16+64+2*row;
    return mx ? (half_scale){16384,(int)s[0]-127} : half_decode(s[0]|((unsigned)s[1]<<8));
}

static int zero_for(const uint8_t *rec,unsigned g,unsigned row)
{
    return (rec[g*16+row/2]>>(4*(row&1)))&15;
}

void c30_native_project(const uint8_t *packed,unsigned rows,unsigned cols,unsigned g,
                        unsigned mx,const float *x,float *y)
{
    int32_t q[INTER];
    activation a;
    if (!cols || cols>INTER || (g!=32 && g!=64) || cols%g || mx>1) return;
    for (unsigned i=0;i<cols;i++) {
        const double v=round((double)x[i]*65536);
        q[i]=v<-2147483584.0 ? -2147483584 : v>2147483584.0 ? 2147483584 : (int32_t)v;
    }
    a8(&a,q,cols,g);
    const unsigned groups=cols/g;
    const size_t stride=(size_t)g*16+128;
    for (unsigned from=0;from<rows;from+=32) {
        const unsigned count=rows-from<32 ? rows-from:32;
        int64_t accumulator[32]={0};
        for (unsigned k=0;k<groups;k++) {
            const uint8_t *rec=packed+((size_t)(from/32)*groups+k)*stride;
            const int8_t *act=a.code+k*g;
            for (unsigned i=0;i<count;i++) {
                int dot=0;
                for (unsigned j=0;j<g;j++)
                    dot+=unpack_nibble(code(rec,g,i,j),(int)mx)*act[j];
                if (!mx) dot-=zero_for(rec,g,i)*a.sum[k];
                accumulator[i]=acc48(accumulator[i]+scale_term(dot,a.scale[k],scale_for(rec,g,i,mx),mx));
            }
        }
        for(unsigned i=0;i<count;i++)
            y[from+i]=(float)full_q16(accumulator[i])*0x1p-16f;
    }
}

void c30_native_embed(const uint8_t *packed,unsigned rows,unsigned cols,unsigned g,
                      unsigned mx,unsigned token,float *y)
{
    if (token>=rows || (g!=32 && g!=64) || cols%g || mx>1) return;
    const size_t stride=(size_t)g*16+128;
    const unsigned groups=cols/g,row=token%32;
    for (unsigned k=0;k<groups;k++) {
        const uint8_t *rec=packed+((size_t)(token/32)*groups+k)*stride;
        const half_scale sc=scale_for(rec,g,row,mx);
        const int zp=mx ? 0:zero_for(rec,g,row);
        for(unsigned i=0;i<g;i++) {
            int w=unpack_nibble(code(rec,g,row,i),(int)mx)-zp;
            y[k*g+i]=(float)full_q16(scale_term(w,(half_scale){16384,0},sc,mx))*0x1p-16f;
        }
    }
}
