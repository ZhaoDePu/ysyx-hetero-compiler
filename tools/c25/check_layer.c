/* Replay the portable Layer 0 golden with a separately supplied vpack. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct model model;
model *q15_open(const char *);
void q15_close(model *);
void q15_reset(model *);
int q15_step(model *,unsigned,int32_t *);
int q15_rewind(model *,unsigned);
int q15_probe_enable(model *);
int q15_probe_layer0(model *,int32_t *,uint8_t *);

typedef struct { int32_t hidden[1536]; uint8_t kv[528]; } state;
static int capture(model *m,uint32_t token,state *out)
{
    return q15_step(m,token,NULL) || q15_probe_layer0(m,out->hidden,out->kv);
}
static int tokens(uint32_t ids[12],const char *path)
{
    FILE *f=fopen(path,"r");
    if (!f) return -1;
    for (unsigned i=0;i<12;++i) {
        unsigned v;
        if (fscanf(f,"%u",&v)!=1 || v>=151936) { fclose(f); return -1; }
        ids[i]=v;
    }
    return fclose(f);
}
static int replay(model *m,const uint32_t ids[12],const state gold[8])
{
    state current,before[4];
    if (q15_probe_enable(m)) return 0;
    for (unsigned j=0;j<=4;++j) {
        q15_reset(m);
        for (unsigned i=0;i<8;++i)
            if (capture(m,ids[i],&current) || memcmp(&current,gold+i,sizeof current))
                return 0;
        if (q15_rewind(m,4+j)) return 0;
        for (unsigned i=0;i<4;++i)
            if (capture(m,ids[8+i],before+i)) return 0;
        q15_reset(m);
        for (unsigned i=0;i<4+j;++i)
            if (capture(m,ids[i],&current)) return 0;
        for (unsigned i=0;i<4;++i)
            if (capture(m,ids[8+i],&current) || memcmp(&current,before+i,sizeof current))
                return 0;
    }
    return 1;
}
int main(int argc,char **argv)
{
    if (argc!=4) return 2;
    uint32_t ids[12];
    state want[8];
    if (tokens(ids,argv[2])) return 2;
    FILE *f=fopen(argv[3],"rb");
    if (!f) return 2;
    const size_t n=fread(want,sizeof *want,8,f);
    const int extra=fgetc(f);
    if (fclose(f) || n!=8 || extra!=EOF) return 2;
    model *m=q15_open(argv[1]);
    if (!m) return 2;
    const int ok=replay(m,ids,want);
    q15_close(m);
    if (ok) puts("C99 L0/KV all accepted prefixes PASS");
    return ok ? 0 : 1;
}
