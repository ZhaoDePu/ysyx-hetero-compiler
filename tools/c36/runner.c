#include "runner.h"
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

extern void c30_native_embed(const uint8_t *,unsigned,unsigned,unsigned,unsigned,unsigned,float *);

enum { MAGIC=0x50363343, REFERENCE=0x52363343, VOCAB=248320, STAGES=25, MAX_CONTEXT=128 };

static uint32_t u32(const uint8_t *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1]<<8 | (uint32_t)p[2]<<16 | (uint32_t)p[3]<<24;
}

static int read_file(const char *dir,const char *file,void *out,size_t capacity,size_t *n)
{
    char path[4096];
    const int len=snprintf(path,sizeof(path),"%s/%s",dir,file);
    if(len<0 || (size_t)len>=sizeof(path)) return -1;
    FILE *f=fopen(path,"rb");
    if(!f) return -1;
    *n=fread(out,1,capacity,f);
    const int bad=fgetc(f)!=EOF || ferror(f);
    return fclose(f) || bad ? -1:0;
}

static int fits(uint64_t region,uint64_t size,uint64_t at,uint64_t n)
{
    return !(at&63u) && at>=region && at-region<=size && n<=size-(at-region);
}

static uint32_t round_page(uint32_t n)
{
    return (n+4095u)&~4095u;
}

/* R4 bring-up validated 32-bit aligned loads/stores on Device memory. */
static void pool_write(const struct c36_memory *m,uint32_t dst,const void *src,size_t n)
{
    if(!m->device_words) {
        memcpy(m->ddr+dst,src,n);
        return;
    }
    volatile uint32_t *w=(volatile uint32_t *)(m->ddr+dst);
    const uint8_t *b=src;
    for(size_t i=0;i<n/4;++i) w[i]=u32(b+4*i);
}

static void pool_copy(const struct c36_memory *m,uint32_t dst,uint32_t src,size_t n)
{
    if(!m->device_words) {
        memcpy(m->ddr+dst,m->ddr+src,n);
        return;
    }
    volatile uint32_t *w=(volatile uint32_t *)(m->ddr+dst);
    volatile const uint32_t *r=(volatile const uint32_t *)(m->ddr+src);
    for(size_t i=0;i<n/4;++i) w[i]=r[i];
}

static void pool_zero(const struct c36_memory *m,uint32_t at,uint32_t end)
{
    if(!m->device_words) {
        memset(m->ddr+at,0,end-at);
        return;
    }
    volatile uint32_t *w=(volatile uint32_t *)(m->ddr+at);
    for(size_t i=0;i<(end-at)/4;++i) w[i]=0;
}

static uint32_t pool_word(const struct c36_memory *m,uint32_t at)
{
    if(!m->device_words) return u32(m->ddr+at);
    return *(volatile uint32_t *)(m->ddr+at);
}

static void embed(const struct c36_memory *m,uint32_t matrix,unsigned width,
                  uint32_t token,float *out)
{
    if(!m->device_words) {
        c30_native_embed(m->ddr+matrix,VOCAB,width,64,0,token,out);
        return;
    }
    uint32_t w[9216];
    const unsigned rows=width/64*1152/4;
    const unsigned tile_bytes=rows*4;
    const uint32_t base=matrix+(token/32)*tile_bytes;
    for(unsigned i=0;i<rows;++i) w[i]=pool_word(m,base+i*4);
    c30_native_embed((const uint8_t *)w,32,width,64,0,token%32,out);
}

static int pool_file(FILE *f,const struct c36_memory *m,uint32_t at,uint32_t n)
{
    if(!m->device_words) {
        for(uint32_t off=0;off<n;) {
            const size_t size=n-off>1048576u?1048576u:n-off;
            if(fread(m->ddr+at+off,1,size,f)!=size) return -1;
            off+=(uint32_t)size;
        }
    } else {
        uint32_t buffer[4096];
        if((at|n)&3u) return -1;
        for(uint32_t off=0;off<n;) {
            const size_t size=n-off>sizeof(buffer)?sizeof(buffer):n-off;
            if(fread(buffer,1,size,f)!=size) return -1;
            pool_write(m,at+off,buffer,size);
            off+=(uint32_t)size;
        }
    }
    return fgetc(f)!=EOF || ferror(f) ? -1:0;
}

static int static_upload(const char *dir,const struct c36_memory *m,uint32_t at,uint32_t n)
{
    char path[4096];
    const int length=snprintf(path,sizeof(path),"%s/static.bin",dir);
    if(length<0 || (size_t)length>=sizeof(path)) return -1;
    FILE *f=fopen(path,"rb");
    if(!f) return -1;
    const int result=pool_file(f,m,at,n);
    return fclose(f) || result ? -1:0;
}

static int state_copy(const struct c36_memory *m,const uint32_t stage[23],
                      unsigned model_layer,const uint8_t *dir,unsigned bank,unsigned pos,
                      uint32_t state,unsigned context)
{
    const uint32_t out=stage[C36_OUT], n=stage[C36_OUT_N];
    const uint8_t kind=dir[1], slot=dir[10];
    static const uint32_t dn_bytes=1048576u, conv_bytes=73728u, kv_bytes=1088u;
    if(dir[0]!=model_layer || kind>1 || dir[11]) return -1;
    if(kind==0) {
        if(slot>=18 || stage[C36_KV] || stage[C36_KV+1] || stage[C36_KV+2]) return -1;
        const uint32_t d=state+(bank*18u+slot)*(dn_bytes+conv_bytes);
        if(stage[C36_DN+1]!=d || stage[C36_DN+2]!=dn_bytes ||
           stage[C36_CONV+1]!=d+dn_bytes || stage[C36_CONV+2]!=conv_bytes ||
           !fits(out,n,stage[C36_DN],dn_bytes) || !fits(out,n,stage[C36_CONV],conv_bytes))
            return -1;
        pool_copy(m,d,stage[C36_DN],dn_bytes);
        pool_copy(m,d+dn_bytes,stage[C36_CONV],conv_bytes);
    } else {
        if(slot>=6 || stage[C36_DN] || stage[C36_DN+1] || stage[C36_DN+2] ||
           stage[C36_CONV] || stage[C36_CONV+1] || stage[C36_CONV+2]) return -1;
        const uint32_t target=state+36u*(dn_bytes+conv_bytes)+(slot*context+pos)*kv_bytes;
        if(stage[C36_KV+1]!=target || stage[C36_KV+2]!=kv_bytes ||
           !fits(out,n,stage[C36_KV],kv_bytes)) return -1;
        pool_copy(m,target,stage[C36_KV],kv_bytes);
    }
    return 0;
}

static int run_stage(const char *path,const uint32_t plan[10],unsigned i,
                     const struct c36_memory *m,c36_submit submit,void *opaque,
                     uint32_t clk,uint64_t *wall,struct c36_stage *out)
{
    struct c36_stage s;
    uint8_t image[C36_NPC_BYTES];
    size_t n;
    s.path=path;
    uint32_t *z=s.meta;
    if(read_file(path,"meta.bin",z,sizeof(s.meta),&n) || n!=sizeof(s.meta) ||
       z[C36_INDEX]!=i || z[C36_CONST]!=plan[8] || z[C36_CONST_N]>plan[9]-plan[8] ||
       z[C36_OUT]!=plan[9] || !z[C36_OUT_N] || z[C36_OUT_N]>plan[2]-plan[9] ||
               z[C36_OUT_N]>3u*1048576u ||
       z[C36_QUEUES+5] || z[C36_QUEUES+6] ||
       read_file(path,"npc.bin",image,sizeof(image),&n) ||
       c36_relocate(image,n,s.npc,&s.npc_n,m->base,plan[2],z[C36_OUT],z[C36_OUT_N],plan[5]) ||
       read_file(path,"vc.bin",s.vc,sizeof(s.vc),&s.vc_n) || !s.vc_n || s.vc_n%4u ||
       static_upload(path,m,z[C36_CONST],z[C36_CONST_N]))
        return -2;
    uint64_t cycles=0;
    if(submit(opaque,m,&s,&cycles) || (clk && !cycles) || cycles>UINT64_MAX-*wall) return -3;
    *wall+=cycles;
    *out=s;
    return 0;
}

static int decode_history(const char *root,const uint32_t plan[10],unsigned i,
                          unsigned pos,const struct c36_memory *m,c36_submit submit,
                          void *opaque,uint32_t clk,uint64_t *wall)
{
    char path[3968];
    struct c36_stage s;
    for(unsigned part=0, done=0;done<pos;++part) {
        const unsigned count=pos-done>15 ? 15 : pos-done;
        const int length=snprintf(path,sizeof(path),"%s/token%03u/%02u-kv%02u",root,pos,i,part);
        if(length<0 || (size_t)length>=sizeof(path)) return -2;
        int ret=run_stage(path,plan,i,m,submit,opaque,clk,wall,&s);
        if(ret) return ret;
        uint32_t view[12];
        size_t n;
        if(s.meta[C36_OUT_N]>3u*1048576u ||
           read_file(path,"view.bin",view,sizeof(view),&n) || n!=sizeof(view)) return -4;
        for(unsigned h=0;h<4;++h) {
            const uint32_t target=plan[9]+3u*1048576u+(h*MAX_CONTEXT+done)*1024u;
            if(view[3*h+1]!=target || view[3*h+2]!=count*1024u ||
               !fits(s.meta[C36_OUT],s.meta[C36_OUT_N],view[3*h],view[3*h+2]))
                return -4;
            pool_copy(m,target,view[3*h],view[3*h+2]);
        }
        done+=count;
    }
    return 0;
}

static int load_weights(const char *weights,uint32_t bytes,const struct c36_memory *m)
{
    if(!weights) return -1;
    FILE *f=fopen(weights,"rb");
    if(!f) return -1;
    int result=pool_file(f,m,0,bytes);
    return fclose(f) || result ? -1:0;
}

int c36_run(const char *root,const char *weights,const struct c36_memory *m,uint32_t clk,
            unsigned steps,c36_submit submit,void *opaque)
{
    uint32_t plan[10], token, state, prompt[512];
    uint8_t table[8192];
    char path[3968];
    size_t n, tn;
    uint64_t last,total=0;
    float embedding[2048];
    if(!m || !m->ddr || c36_window(m->base,m->span,&last) ||
       !steps || !submit || read_file(root,"plan.bin",plan,sizeof(plan),&n)
       || n!=sizeof(plan) || (plan[0]!=MAGIC && (clk || plan[0]!=REFERENCE)) || plan[1]>m->span || plan[2]>m->span
       || !plan[1] || plan[1]>m->span || plan[3]!=round_page(plan[1])
       || (plan[4]!=4096 && (clk || plan[4]!=8192)) || steps>(plan[6]&65535u)
       || plan[7]>=VOCAB || plan[8]>m->span || plan[9]>m->span || (plan[4]==4096 && plan[2]>(496u<<20)))
        return -1;
    const uint32_t width=plan[4]/4, embed_size=width/1024*143032320u;
    state=plan[3]+plan[4];
    const uint32_t prompts=plan[6]>>16;
    unsigned context=MAX_CONTEXT;
    if(plan[0]==REFERENCE && plan[8]==round_page(state+36u*1122304u+6u*512u*1088u)) context=512;
    if((plan[6]&65535u)>context || prompts>steps || (prompts && plan[0]!=REFERENCE)
       || plan[8]!=round_page(state+36u*1122304u+6u*context*1088u)
       || plan[9]!=plan[8]+(2u<<20) || plan[2]!=plan[9]+(4u<<20)
       || read_file(root,"C31L.bin",table,sizeof(table),&tn) || tn<68
       || u32(table)!=0x4c313343u || u32(table+4)!=0x00190001u || u32(table+24)!=width
       || u32(table+32)!=VOCAB || u32(table+8)!=64 || tn<64+24*16u)
        return -1;
    const uint32_t mr=u32(table+12),hd=u32(table+48);
    if(hd>1024 || mr>tn || 16u*hd+16u>tn-mr) return -1;
    const uint8_t *embtab=table+mr+16u*hd;
    if(u32(embtab)!=plan[5] || plan[5]&63u ||
       u32(embtab+4)!=embed_size || !fits(0,plan[1],plan[5],embed_size)) return -1;

    if(prompts) {
        if(read_file(root,"prompt.bin",prompt,prompts*sizeof(*prompt),&n)
            || n!=prompts*sizeof(*prompt)) return -1;
        for(unsigned i=0;i<prompts;++i) if(prompt[i]>=VOCAB) return -1;
    }

    if(load_weights(weights,plan[1],m)) return -1;
    pool_zero(m,plan[1],plan[2]);
    token=plan[7];
    for(unsigned pos=0;pos<steps;++pos) {
        if(pos<prompts) token=prompt[pos];
        embed(m,plan[5],width,token,embedding);
        pool_write(m,plan[3],embedding,plan[4]);
        uint64_t wall=0;
        const unsigned next_bank=(pos+1u)&1u;
        for(unsigned i=0;i<STAGES;++i) {
            struct c36_stage s;
            if(plan[0]==MAGIC && i<24 && table[65+16u*i]==1 && pos>8) {
                int ret=decode_history(root,plan,i,pos,m,submit,opaque,clk,&wall);
                if(ret) return ret;
            }
            const int len=snprintf(path,sizeof(path),"%s/token%03u/%02u",root,pos,i);
            if(len<0 || (size_t)len>=sizeof(path)) return -2;
            const int ret=run_stage(path,plan,i,m,submit,opaque,clk,&wall,&s);
            if(ret) return ret;
            const uint32_t *z=s.meta;
            if(i<24) {
                if(z[C36_TOP] || !fits(z[C36_OUT],z[C36_OUT_N],z[C36_HIDDEN],plan[4]) ||
                   state_copy(m,z,i,table+64+16u*i,next_bank,pos,state,context)) return -4;
                pool_copy(m,plan[3],z[C36_HIDDEN],plan[4]);
            } else {
                if(!fits(z[C36_OUT],z[C36_OUT_N],z[C36_TOP],64)) return -4;
                uint32_t next=pool_word(m,z[C36_TOP]+4), score=pool_word(m,z[C36_TOP]);
                if(next>=VOCAB || (score&0x7fffffffu)>0x7f800000u || wall>UINT64_MAX-total)
                    return -4;
                total+=wall;
                if(clk) {
                    printf("{\"event\":\"commit\",\"position\":%u,\"input\":%" PRIu32
                           ",\"token\":%" PRIu32 ",\"cycles\":%" PRIu64
                           ",\"clock_hz\":%" PRIu32 ",\"ms\":%.9f,\"bank\":%u}\n",
                           pos,token,next,wall,clk,wall*1000.0/clk,next_bank);
                } else {
                    printf("{\"event\":\"commit\",\"position\":%u,\"input\":%" PRIu32
                           ",\"token\":%" PRIu32 ",\"backend\":\"wave2-reference\",\"bank\":%u}\n",
                           pos,token,next,next_bank);
                }
                fflush(stdout);
                token=next;
            }
        }
    }
    return 0;
}


int c36_probe_history(const char *root,const char *weights,const struct c36_memory *m,
                      uint32_t clk,c36_submit submit,void *opaque)
{
    uint32_t plan[10], p[4];
    uint64_t end,cycles=0;
    struct c36_stage job;
    size_t n;
    char path[3968];
    if(!m || !m->ddr || !clk || c36_window(m->base,m->span,&end) ||
       read_file(root,"plan.bin",plan,sizeof(plan),&n) || n!=sizeof(plan) ||
       read_file(root,"probe.bin",p,sizeof(p),&n) || n!=sizeof(p) ||
       plan[0]!=MAGIC || plan[1]>plan[2] || plan[2]>m->span || plan[3]!=round_page(plan[1])
       || plan[4]!=4096 || plan[8]>plan[2] || plan[9]!=plan[8]+(2u<<20)
       || plan[2]!=plan[9]+(4u<<20) || p[0]!=127 || p[1]!=3 || p[3]!=127u*1088u
       || p[2]!=plan[3]+4096+36u*1122304u || !fits(0,plan[8],p[2],p[3]))
        return -1;
    if(load_weights(weights,plan[1],m)) return -1;
    pool_zero(m,plan[1],plan[2]);
    if(read_file(root,"hidden.bin",m->ddr+plan[3],4096,&n) || n!=4096 ||
       read_file(root,"history.bin",m->ddr+p[2],p[3],&n) || n!=p[3]) return -1;
    int rc=decode_history(root,plan,p[1],p[0],m,submit,opaque,clk,&cycles);
    if(rc) return rc;
    int len=snprintf(path,sizeof(path),"%s/token%03u/%02u",root,p[0],p[1]);
    if(len<0 || (size_t)len>=sizeof(path)) return -1;
    rc=run_stage(path,plan,p[1],m,submit,opaque,clk,&cycles,&job);
    if(rc) return rc;
    if(job.meta[C36_KV+1]!=p[2]+p[3] || job.meta[C36_KV+2]!=1088 ||
       !fits(job.meta[C36_OUT],job.meta[C36_OUT_N],job.meta[C36_KV],1088))
        return -1;
    pool_copy(m,p[2]+p[3],job.meta[C36_KV],1088);
    printf("{\"event\":\"history_probe\",\"context\":128,\"chunks\":9,\"cycles\":%" PRIu64 "}\n",cycles);
    return 0;
}
