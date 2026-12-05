/* Capability-selected C37 loader with the unchanged C36 transport fallback. */
#define main c36_board_main
#include "../c36/board.c"
#undef main

enum { C37_PLAN=0x50373343u, C37_CAPS=0x1f77u, C37_VC_BYTES=4096, C37_RECORD_WORDS=11 };

struct plan {
    uint32_t words[C37_RECORD_WORDS];
    uint8_t npc[C36_NPC_BYTES],vc[C37_VC_BYTES];
    size_t npc_n;
};

static int sibling(const char *root,const char *name,char out[4096])
{
    int n=snprintf(out,4096,"%s/%s",root,name);
    return n<0 || n>=4096;
}

static int read_image(const char *root,const char *name,void *dst,size_t capacity,size_t *n)
{
    char path[4096];
    if(sibling(root,name,path)) return -1;
    FILE *f=fopen(path,"rb");
    if(!f) return -1;
    *n=fread(dst,1,capacity,f);
    const int bad=fgetc(f)!=EOF || ferror(f);
    return fclose(f) || bad ? -1:0;
}

static void put_u32(uint8_t *was,uint32_t v)
{
    for(unsigned i=0;i<4;++i) was[i]=(uint8_t)(v>>(8*i));
}

static int load_plan(const struct options *o,struct plan *p)
{
    size_t n;
    if(read_image(o->stages,"load.bin",p->words,sizeof(p->words),&n) || n!=sizeof(p->words) ||
       read_image(o->stages,"npc.bin",p->npc,sizeof(p->npc),&p->npc_n) ||
       read_image(o->stages,"vc.bin",p->vc,sizeof(p->vc),&n) || n!=sizeof(p->vc) ||
       p->npc_n<72 || p->npc_n%4u || p->words[0]!=C37_PLAN ||
       p->words[1]!=C37_CAPS || p->words[2]!=p->words[5] || p->words[3]>o->ddr_size ||
       p->words[4]>p->words[3] || p->words[5]>p->words[4] || p->words[6]>p->words[3] ||
       p->words[3]-p->words[6]<64 || p->words[7]>p->words[3]-p->words[4] ||
       p->words[8]>p->words[4]-p->words[5] || p->words[9]>p->npc_n-72u ||
       p->words[10]>1 || p->words[9]%64 || u32(p->npc+p->words[9])!=C37_PLAN ||
       u32(p->npc+p->words[9]+28)!=p->words[3] || u32(p->npc+p->words[9]+68)!=0)
        return -1;

    const uint32_t width=p->words[8], peak=p->words[3];
    const uint32_t params_at=p->words[9];
    if(u32(p->npc+params_at+4)==params_at+88u) {
        const uint8_t *params=p->npc+params_at;
        const uint32_t scratch=u32(params+44), second=u32(params+52), kv=u32(params+60);
        if(p->npc_n<params_at+88u || u32(params+84)!=0 || !p->words[10] ||
           scratch<p->words[4] || second<scratch || second-scratch!=(6u<<20) ||
           second>peak || peak-second!=width ||
           kv>p->words[4] || p->words[4]-kv<6u*128u*1088u ||
           ((scratch|second|kv)&63u))
            return -1;
    }
    if((width!=4096 && width!=8192) || peak>(width==4096 ? (496u<<20):(1280u<<20)) ||
       ((p->words[2]|p->words[3]|p->words[4]|p->words[5]|p->words[6]|p->words[7])&63u))
        return -1;
    uint8_t *args=p->npc+p->words[9];
    put_u32(args+32,(uint32_t)o->ddr_base);
    put_u32(args+36,(uint32_t)(o->ddr_base>>32));
    return 0;
}

static int file_words(const char *path,uint8_t *where,uint32_t count)
{
    FILE *f=fopen(path,"rb");
    if(!f) return -1;
    uint8_t buffer[16384];
    uint32_t at=0;
    while(at<count) {
        size_t n=count-at;
        if(n>sizeof(buffer)) n=sizeof(buffer);
        if(fread(buffer,1,n,f)!=n) {
            fclose(f);
            return -1;
        }
        upload((volatile uint32_t *)(where+at),buffer,n);
        at+=(uint32_t)n;
    }
    const int bad=fgetc(f)!=EOF || ferror(f);
    return fclose(f) || bad ? -1:0;
}

static int launch22(volatile uint32_t *r,uint64_t *cycles)
{
    const uint32_t epoch=r[EPOCH];
    if(r[STATUS]&1u || epoch>=UINT32_MAX-1u) return -1;
    /* START also arms the next IRQ; its epoch excludes the previous one. */
    const uint64_t begin=monotonic_ns();
    if(!begin) return -1;
    r[START]=1;
    barrier();
    const struct timespec interval={0,50000};
    for(;;) {
        const uint64_t now=monotonic_ns();
        if(now<begin || now-begin>=UINT64_C(120000000000)) return -1;
        const uint32_t seen=r[EPOCH],status=r[STATUS],again=r[EPOCH];
        if(seen==again) {
            const int done=c30_completion(epoch+1u,seen,status);
            if(done<0) return -1;
            if(done==1) {
                const uint32_t hi=r[CYC_HI],lo=r[CYC_LO];
                if(hi!=r[CYC_HI] || seen!=r[EPOCH]) continue;
                barrier();
                *cycles=(uint64_t)hi<<32|lo;
                return *cycles ? 0:-1;
            }
        }
        nanosleep(&interval,NULL);
    }
}

extern void c30_native_embed(const uint8_t *,unsigned,unsigned,unsigned,unsigned,unsigned,float *);

static int next_hidden(volatile uint32_t *memory,const struct plan *p,uint32_t token)
{
    /* Tied native W4 tile. The exact same embedding unpacker is used by C36. */
    const uint8_t *param=p->npc+p->words[9];
    const uint32_t directory=u32(param+4);
    if(directory>p->npc_n-64) return -1;
    const uint8_t *table=p->npc+directory;
    const uint32_t first=u32(table+12), head=u32(table+48);
    if(head>256 || first>p->npc_n-directory || 16u*(head+1u)>p->npc_n-directory-first)
        return -1;
    const uint32_t tied=u32(table+first+head*16);
    const unsigned width=p->words[8]/4, rows=width/64*1152/4;
    const uint64_t at=tied+(uint64_t)(token/32)*rows*4;
    if(at+rows*4>p->words[2] || (at&63u)) return -1;
    uint32_t tile[9216];
    float hidden[2048];
    for(unsigned i=0;i<rows;++i) tile[i]=memory[at/4+i];
    c30_native_embed((const uint8_t *)tile,32,width,64,0,token%32,hidden);
    upload(memory+p->words[5]/4,(const uint8_t *)hidden,p->words[8]);
    return 0;
}

static int execute22(volatile uint32_t *r,const struct options *o,const struct plan *p,uint64_t last)
{
    void *raw;
    uint8_t *addr;
    size_t n;
    const int fd=map_ddr(o,&raw,&addr,&n);
    if(fd<0) return -1;
    char constant_path[4096],prompt_path[4096];
    const uint32_t *x=p->words;
    int status=-1;
    if(sibling(o->stages,"constants.bin",constant_path) || sibling(o->stages,"input.bin",prompt_path) ||
       file_words(o->weights,addr,x[2])) goto close;
    volatile uint32_t *memory=(volatile uint32_t *)addr;
    for(uint32_t i=x[2]/4;i<x[3]/4;++i) memory[i]=0;
    if(file_words(constant_path,addr+x[4],x[7]) || file_words(prompt_path,addr+x[5],x[8]))
        goto close;
    for(unsigned i=0;i<8;++i) r[(0x110+20*i)/4]=0;
    r[0x100/4]=(uint32_t)o->ddr_base;
    r[0x104/4]=(uint32_t)(o->ddr_base>>32);
    r[0x108/4]=(uint32_t)last;
    r[0x10c/4]=(uint32_t)(last>>32);
    r[0x110/4]=1;
    r[CONTROL]=2;
    r[WATCHDOG]=0;
    upload(r+TCM,p->npc,p->npc_n);
    upload(r+VC,p->vc,sizeof(p->vc));
    barrier();
    const int cached=u32(p->npc+x[9]+4)==x[9]+88u;
    for(unsigned pos=0;pos<o->steps;++pos) {
        if(pos) {
            r[TCM+(x[9]+64)/4]=pos&1u;
            r[TCM+(x[9]+68)/4]=pos;
            /* The preceding launch committed. Its own native record is the
             * only new entry not yet decoded into the private history view. */
            if(cached) r[TCM+(x[9]+84)/4]=pos-1;
            barrier();
        }
        uint64_t cycles;
        if(launch22(r,&cycles)) goto close;
        const uint32_t token=memory[x[6]/4];
        if(token>=248320) goto close;
        printf("{\"event\":\"commit\",\"backend\":\"gen22\",\"position\":%u,\"starts\":1,"
               "\"token\":%" PRIu32 ",\"cycles\":%" PRIu64 ",\"pl_ms\":%.9f}\n",
               pos,token,cycles,cycles*1000.0/o->hz);
        fflush(stdout);
        if(pos+1<o->steps && next_hidden(memory,p,token)) goto close;
    }
    status=0;
close:
    if(!(r[STATUS]&1u)) {r[START]=4;barrier();}
    munmap(raw,n);
    close(fd);
    return status;
}

int main(int argc,char **arg)
{
    const char *fallback=NULL;
    /* Remove C37-only arguments before giving the ordinary flags to C36. */
    for(int i=1;i<argc;++i) if(!strcmp(arg[i],"--fallback-stages")) {
        if(i+1>=argc || fallback) return 2;
        fallback=arg[i+1];
        for(int j=i+2;j<argc;++j) arg[j-2]=arg[j];
        argc-=2;
        --i;
    }
    struct options o={0};
    uint64_t last;
    if(argc==2 && !strcmp(arg[1],"--version")) {puts("valence_gen2_e2e Gen2.2 C41");return 0;}
    int check_plan=argc>1 && !strcmp(arg[1],"--check-plan");
    if(check_plan) {
        /* Reuse the ordinary parsing and DDR aperture rules for the offline audit. */
        arg[1]="--check-window";
    }
    if(parse(&o,argc,arg) || c36_window(o.ddr_base,o.ddr_size,&last))
        return c36_board_main(argc,arg);
    if(o.audit && !check_plan) return c36_board_main(argc,arg);
    if(!o.stages) return 2;

    char manifest[4096];
    if(sibling(o.stages,"load.bin",manifest)) return 2;
    const int native=access(manifest,F_OK)==0;
    if(!native) return c36_board_main(argc,arg);
    struct plan p;
    if(load_plan(&o,&p)) {
        fputs("C37 plan, descriptor image or memory aperture rejected\n",stderr);
        return 2;
    }
    if(check_plan) {
        printf("{\"required_caps\":%" PRIu32 ",\"npc_bytes\":%zu,\"vc_bytes\":%zu,\"pool_bytes\":%" PRIu32 "}\n",
               p.words[1],p.npc_n,sizeof(p.vc),p.words[3]);
        return 0;
    }
    if(!o.weights || !o.uio || o.iomem_snapshot || c36_check_iomem("/proc/iomem",o.ddr_base,last))
        return 2;
    void *raw;
    int fd=devmap(o.uio,o.mmio_offset,MMIO_SIZE,1,&raw);
    if(fd<0) return 2;
    volatile uint32_t *r=raw;
    const enum c30_profile profile=c30_select_plan(r[0],r[1],r[2],p.words[1]);
    if(profile!=C30_GEN22) {
        const enum c30_profile legacy=c30_select_plan(r[0],r[1],r[2],255);
        if(legacy==C30_P2C && fallback) {
            munmap(raw,MMIO_SIZE);
            close(fd);
            for(int i=1;i+1<argc;++i) if(!strcmp(arg[i],"--stages")) {
                arg[i+1]=(char *)fallback;
                break;
            }
            return c36_board_main(argc,arg);
        }
        fputs("firmware lacks this native plan's Gen2.2 capabilities; select C36 --stages for Gen2.1\n",stderr);
        munmap(raw,MMIO_SIZE); close(fd); return 2;
    }
    const int result=o.steps==1 || p.words[10] ? execute22(r,&o,&p,last):-1;
    munmap(raw,MMIO_SIZE);
    close(fd);
    return result ? 1:0;
}
