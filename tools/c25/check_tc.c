/* Standalone C99 verifier for packed TC golden vectors. No SDK dependencies. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint32_t u32(const unsigned char *p)
{
    return (uint32_t)p[0]|(uint32_t)p[1]<<8|(uint32_t)p[2]<<16|(uint32_t)p[3]<<24;
}
static int s8(unsigned char n) { return (int)(n^128)-128; }

static int symbol(const unsigned char *p,unsigned width,unsigned i)
{
    unsigned off=i*width;
    unsigned w=p[off/8];
    if (off%8+width>8) w|=(unsigned)p[off/8+1]<<8;
    return (int)((w>>(off%8))&((1u<<width)-1));
}

static int decode(unsigned fmt,int v,int zp)
{
    static const int x4[]={0,1,2,3,4,6,8,12};
    if (fmt==0) return s8((unsigned char)v);
    if (fmt==1) return v-zp;
    if (fmt==2) return (v&8 ? -1 : 1)*x4[v&7];
    if (fmt==3) {
        const unsigned exponent=(v>>3)&3, fraction=v&7;
        const int x=exponent ? (8+(int)fraction)<<(exponent-1) : (int)fraction;
        return (v&32 ? -1 : 1)*x;
    }
    return v==2 ? -1 : v==1 ? 1 : 0;
}

static int check(const char *name)
{
    unsigned char raw[4000];
    FILE *f=fopen(name,"rb");
    if (!f) return 0;
    size_t n=fread(raw,1,sizeof raw,f);
    if (ferror(f) || !feof(f)) { fclose(f); return 0; }
    fclose(f);
    if (n<48) return 0;
    const unsigned fmt=u32(raw), mode=u32(raw+4), fold=u32(raw+8),
      m=u32(raw+12), g=u32(raw+16), bits=u32(raw+20);
    static const unsigned wire[]={0,2,3,4,5}, width[]={8,4,4,6,2}, exp[]={127,127,128,130,127};
    if (fmt>4 || mode!=wire[fmt] || bits!=width[fmt] || g!=32 ||
        m!=4 || !(fold==1 || fold==2) || u32(raw+24)!=exp[fmt] || u32(raw+28)!=127)
        return 0;
    const unsigned char *z=raw+32, *a=z+16, *b=a+m*g,
                        *want=b+2*64*(g/4);
    if (n!=(size_t)(want-raw)+2*m*16*8) return 0;
    for (unsigned t=0;t<2;++t)
        for (unsigned r=0;r<m;++r)
            for (unsigned c=0;c<16;++c) {
                int result=0;
                for (unsigned k=0;k<g;++k) {
                    unsigned line=(t*(g/4)+k/4)*64;
                    int code=symbol(b+line,bits,c*4+k%4);
                    if (z[c]>15 || (fmt==4 && code==3)) return 0;
                    result+=decode(fmt,code,z[c])*s8(a[r*g+k]);
                }
                const unsigned char *p=want+8*((t*m+r)*16+c);
                if (u32(p)!=(uint32_t)result || u32(p+4)!=(result<0 ? UINT32_MAX : 0))
                    return 0;
            }
    return 1;
}

int main(int argc,char **argv)
{
    if (argc<2) return 2;
    for (int i=1;i<argc;++i) if (!check(argv[i])) {
        fprintf(stderr,"TC FAIL %s\n",argv[i]);
        return 1;
    }
    printf("C99 TC checks passed: %d\n",argc-1);
    return 0;
}
