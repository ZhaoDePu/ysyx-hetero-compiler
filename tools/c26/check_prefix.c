#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* Uses genuine VC DN input. A row is SRAM-resident in hardware and stored
 * in DDR as FP32. The separate C99 test checks transaction routing over it. */
void c26_dn_row(float *,const float *,const float *,float,float,float,float *);

enum { WIDTH=128, TEST_STEPS=5 };
static int load(const char *path,float *blob)
{
    FILE *f=fopen(path,"rb");
    if(!f) return 0;
    size_t n=fread(blob,sizeof *blob,3*WIDTH+3,f);
    int tail=fgetc(f);
    fclose(f);
    return n==3*WIDTH+3 && tail==EOF;
}
static void step(float *row,const float *blob,unsigned i)
{
    const float a=blob[3*WIDTH], b=blob[3*WIDTH+1];
    const float v=blob[3*WIDTH+2]+(float)i*0x1p-12f;
    float out;
    c26_dn_row(row,blob+WIDTH,blob+2*WIDTH,a,b,v,&out);
}

int main(int argc,char **argv)
{
    float in[3*WIDTH+3],base[WIDTH],shadow[WIDTH],truth[WIDTH];
    if(argc!=2 || !load(argv[1],in)) return 2;
    memcpy(base,in,sizeof base);
    for(unsigned accepted=0;accepted<=TEST_STEPS;++accepted) {
        memcpy(shadow,base,sizeof shadow);
        for(unsigned i=0;i<TEST_STEPS;++i) step(shadow,in,i);
        if(accepted!=TEST_STEPS) {
            memcpy(shadow,base,sizeof shadow);
            for(unsigned i=0;i<accepted;++i) step(shadow,in,i);
        }
        memcpy(truth,base,sizeof truth);
        for(unsigned i=0;i<accepted;++i) step(truth,in,i);
        if(memcmp(shadow,truth,sizeof shadow)!=0) return 1;
        if(memcmp(base,in,sizeof base)!=0) return 1;
    }
    puts("C26_C99_PREFIX_PASS prefixes=6 state_bytes=512");
    return 0;
}
