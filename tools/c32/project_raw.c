
#include "../c30/native_ref.c"

void c32_native_w4_raw(const uint8_t *packed,unsigned rows,unsigned cols,unsigned g,
                       const float *x,int32_t *y)
{
    int32_t q[INTER];
    activation a;
    if (!cols || cols>INTER || g!=64 || cols%g) return;
    for (unsigned i=0;i<cols;i++) {
        const double v=round((double)x[i]*65536);
        q[i]=v<-2147483584.0 ? -2147483584 : v>2147483584.0 ? 2147483584 : (int32_t)v;
    }
    a8(&a,q,cols,g);
    const unsigned groups=cols/g;
    const size_t stride=(size_t)g*16+128;
    for (unsigned from=0;from<rows;from+=32) {
        const unsigned count=rows-from<32 ? rows-from : 32;
        int64_t accumulator[32]={0};
        for (unsigned k=0;k<groups;k++) {
            const uint8_t *rec=packed+((size_t)(from/32)*groups+k)*stride;
            const int8_t *act=a.code+k*g;
            for (unsigned i=0;i<count;i++) {
                int dot=0;
                for (unsigned j=0;j<g;j++) dot+=(int)code(rec,g,i,j)*act[j];
                dot-=(int)zero_for(rec,g,i)*a.sum[k];
                accumulator[i]=acc48(accumulator[i]+scale_term(dot,a.scale[k],scale_for(rec,g,i,0),0));
            }
        }
        for (unsigned i=0;i<count;i++) y[from+i]=full_q16(accumulator[i]);
    }
}
