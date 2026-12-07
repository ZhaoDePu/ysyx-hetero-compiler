/* Reuse the frozen C44 Linux transport and its private mapping helpers. */
#define main c44_legacy_main
#include "../gen3_v32/linux.c"
#undef main

#include "chat.h"

struct chat_options {
    struct options hw;
    const char *tokenizer,*mode;
    unsigned max_new,max_ctx,hidden;
    int think,mock;
};

struct hardware {
    struct linux_io io;
    struct g44_board device;
    struct g3_program program;
    struct mtp_plans plans;
    struct official official;
    uint8_t image[G3_MAX_IMAGE];
    FILE *json;
    unsigned switches_at_turn;
    double mhz;
    int attached;
};

static int drained(struct hardware *h)
{
    const uint32_t mask=G44_IDLE|G44_RUNNING|G44_ALL_B;
    const uint32_t done=G44_IDLE|G44_ALL_B;
    if((read_reg(&h->io,G44_STATUS)&mask)==done) return 0;
    write_reg(&h->io,G44_CTRL,G44_CANCEL);
    for(uint32_t n=0;n<h->device.poll_limit;n++){
        if((read_reg(&h->io,G44_STATUS)&mask)==done) return 0;
        wait_poll(NULL);
    }
    return -1;
}

static int hw_close(struct hardware *h)
{
    const int rc=h->attached?drained(h):0;
    if(rc) fputs("Gen3 cancel/drain timed out. Board session must keep the overlay loaded.\n",stderr);
    const int json_error=h->json?fclose(h->json):0;
    close_map(&h->io.bond);
    close_map(&h->io.pool);
    close_map(&h->io.control);
    return rc || json_error;
}

static int span_overlap(const struct mapping *x,const struct mapping *y)
{
    return x->address<y->address+y->size && y->address<x->address+x->size;
}

static int hw_open(struct hardware *h,struct chat_backend *backend,const struct chat_options *o)
{
    const struct options *v=&o->hw;
    struct linux_io *io=&h->io;
    *io=(struct linux_io){.control={.fd=-1},.pool={.fd=-1},.bond={.fd=-1},.cached=1};
    uint8_t header[64];
    if(aux_header(v->aux,header) || !chat_context_supported(le32(header+44)) ||
       (o->max_ctx && o->max_ctx!=le32(header+44)) ||
       (o->hidden && o->hidden!=le32(header+16))){
        fputs("Unsupported Gen3 chat model or context in auxiliary header\n",stderr);
        return -1;
    }
    const uint32_t hidden=le32(header+16);
    const char *pool=v->pool?v->pool:hidden==2048?VALENCE_CBUF_HIGH_PATH:VALENCE_CBUF_DEV_PATH;
    struct g44_span regions[G44_REGIONS]={{0,0}};
    struct g44_io api={io,read_reg,write_reg,wait_poll,stage};
    size_t bytes,tcm_size;
    uint8_t tcm[G3_MAX_IMAGE];
    if(open_map(&io->control,v->uio,0) || io->control.address!=BOARD_BASE ||
       io->control.size<G44_CONTROL_BYTES || read_reg(io,G44_MAGIC)!=G3_MAGIC ||
       read_reg(io,G44_VERSION)!=G44_ABI ||
       (read_reg(io,G44_STATUS)&(G44_IDLE|G44_RUNNING|G44_ALL_B|G44_FAULT))!=(G44_IDLE|G44_ALL_B) ||
       read_reg(io,G44_ERROR)){
        fputs("Gen3 v3.2 control UIO identity or idle check failed\n",stderr);
        return -1;
    }
    const uint32_t caps=read_reg(io,G44_CAPS);
    const unsigned mtp=effective_mtp(v,caps,read_reg(io,G44_BUILD));
    const int use_official=signed_official(v,io,mtp);
    const unsigned prefill=g44_prefill_limit(v->prefill_chunk,caps);
    const unsigned plan_m=prefill>mtp?prefill:mtp;
    const enum draft_mode actual=select_draft(mtp,v->draft,use_official);
    if(read_file(v->program,h->image,sizeof(h->image),&bytes) ||
       g44_parse(&h->program,h->image,bytes,caps) || h->program.m!=1 ||
       h->program.flags!=(unsigned)!strcmp(o->mode,"dual") ||
       load_mtp_plans(&h->plans,&h->program,v->program,plan_m,caps) ||
       read_file(v->tcm,tcm,sizeof(tcm),&tcm_size) || tcm_size!=sizeof(tcm) ||
       le32(tcm+0x3b00)!=0x32424e47 || le32(tcm+0x3b04)!=BOARD_BASE ||
       le32(tcm+0x3b08)!=BOARD_BASE+G44_CTRL || le32(tcm+0x3b0c)!=BOARD_BASE+G44_STATUS ||
       le32(tcm+0x3b10)!=BOARD_BASE+G44_CTRL || le32(tcm+0x3b14)!=BOARD_BASE+G44_MBX ||
       le32(tcm+0x3b18)!=G44_ABI || bytes>0x3280 || memcmp(tcm,h->image,bytes)){
        fputs("Gen3 program, TCM binding, capability or plan mode mismatch\n",stderr);
        return -1;
    }
    if(open_map(&io->pool,pool,1) || open_map(&io->bond,v->bond,0) ||
       io->bond.size<0x100000 || span_overlap(&io->bond,&io->control) ||
       span_overlap(&io->pool,&io->control) || span_overlap(&io->pool,&io->bond) ||
       arrange(io,v,regions) || io->hidden!=hidden || io->max_ctx!=le32(header+44) || validate_weights(io,&h->program) ||
       g44_open(&h->device,&api,regions,io->hidden,io->max_ctx,v->timeout_cycles,v->poll_limit,0)){
        fputs("Gen3 physical pool, Bond UIO or model check failed\n",stderr);
        return -1;
    }
    h->attached=1;
    h->device.ledger=&io->ledger;
    h->device.clock_ns=monotonic_ns;
    h->mhz=v->mhz;
    if(v->telemetry_json && !(h->json=fopen(v->telemetry_json,"a"))){
        perror(v->telemetry_json);
        return -1;
    }
    const uint32_t need=63u|((h->program.flags&1u)?1u<<11:0)|(plan_m>1?G44_CAP_MTP:0);
    for(unsigned i=0;i<4;i++){
        tcm[0x3b1c+i]=(uint8_t)(need>>(8*i));
        tcm[0x3b20+i]=(uint8_t)(g49_timeout(v->timeout_cycles,0,1)>>(8*i));
    }
    if(g44_load_tcm(&h->device,tcm,sizeof(tcm))) return -1;
    if(use_official && official_open(&h->official,io,&h->device,v,&h->plans,plan_m)){
        if(v->draft==DRAFT_MTP){
            fputs("Signed P5-M2 official MTP assets or cbuf allocation are invalid.\n",stderr);
            return -1;
        }
        fputs("Official MTP assets or cbuf allocation are unavailable. Using the C47B path.\n",stderr);
    }
    backend->official=h->official.enabled;
    backend->limit=io->max_ctx;
    backend->mtp=mtp;
    backend->prefill_chunk=prefill;
    backend->last_spec=backend->official?&h->official.last_spec:NULL;
    backend->tune_mtp=!backend->official && actual==DRAFT_AUTO && v->mtp_mode==MTP_AUTO;
    for(unsigned i=0;i<G44_REGIONS;i++){
        const uint64_t end=io->offset[i]+io->size[i];
        if(end>backend->pool_bytes) backend->pool_bytes=end;
    }
    if(backend->official) backend->pool_bytes=h->official.layout.high_water;
    return 0;
}

static int hw_step(void *ctx,uint32_t token,uint32_t *next)
{
    struct hardware *h=ctx;
    struct g44_mail m;
    if(h->official.enabled) return official_prefill(&h->official,&token,1,next,&m);
    uint32_t out[4];
    unsigned delivered=0;
    h->device.next=token;
    if(interrupted || g44_step(&h->device,&h->program,NULL,0,out,&delivered,&m) || delivered!=1){
        fprintf(stderr,"Gen3 decode failed at SEQ_POS=%u STATUS=0x%08x ERROR=%u\n",
                h->device.position,read_reg(&h->io,G44_STATUS),read_reg(&h->io,G44_ERROR));
        return -1;
    }
    *next=out[0];
    return 0;
}

static int hw_prefill(void *ctx,const uint32_t *tokens,unsigned slots,uint32_t *next)
{
    struct hardware *h=ctx;
    struct g44_mail mail;
    if(h->official.enabled) return official_prefill(&h->official,tokens,slots,next,&mail);
    if(interrupted || g44_prefill(&h->device,h->plans.by_m[slots],tokens,next,&mail)){
        fprintf(stderr,"Gen3 prefill failed at SEQ_POS=%u slots=%u STATUS=0x%08x ERROR=%u\n",
                h->device.position,slots,read_reg(&h->io,G44_STATUS),read_reg(&h->io,G44_ERROR));
        return -1;
    }
    return 0;
}

static int hw_batch(void *ctx,uint32_t token,const uint32_t *draft,unsigned count,
                    uint32_t out[4],unsigned *delivered,unsigned *replays)
{
    struct hardware *h=ctx;
    struct g44_mail mail;
    if(h->official.enabled){
        *replays=0;
        return official_decode(&h->official,token,out,delivered,&mail);
    }
    h->device.next=token;
    if(interrupted || g44_optimistic(&h->device,h->plans.by_m,draft,count,out,delivered,replays,&mail)){
        fprintf(stderr,"Gen3 MTP failed at SEQ_POS=%u STATUS=0x%08x ERROR=%u\n",
                h->device.position,read_reg(&h->io,G44_STATUS),read_reg(&h->io,G44_ERROR));
        return -1;
    }
    return 0;
}

static int hw_reset(void *ctx)
{
    struct hardware *h=ctx;
    struct linux_io *io=&h->io;
    if(drained(h) || h->device.poisoned || read_reg(io,G44_ERROR)) return -1;
    if(clear_state(io) || (h->official.enabled && official_clear(&h->official))) return -1;
    write_reg(io,G44_SEQ,0);
    write_reg(io,G44_CONTEXT,0);
    h->device.position=0;
    h->device.next=0;
    return 0;
}

static int hw_begin(void *ctx,const uint8_t *s,size_t n,unsigned prefill)
{
    struct hardware *h=ctx;
    (void)s;
    (void)n;
    (void)prefill;
    if(interrupted || drained(h)) return -1;
    memset(&h->io.ledger,0,sizeof(h->io.ledger));
    h->io.host_sync_ns=h->io.target_copy_bytes=0;
    h->switches_at_turn=h->official.control.switches;
    return 0;
}

static void hw_measure(void *ctx,struct chat_stats *s)
{
    struct hardware *h=ctx;
    const struct g49_ledger *l=&h->io.ledger;
    s->wall=l->cycles[G49_TARGET]+l->cycles[G49_DRAFT]+l->cycles[G49_REPAIR];
    s->error=read_reg(&h->io,G44_ERROR);
    /* HP max-in-flight registers are reset-domain high-water marks. The FPGA
     * counter-clear command does not reset them. The other 21 are counters. */
    memcpy(s->counters,l->counters,sizeof(s->counters));
    for(unsigned i=0;i<3;i++) s->counters[i][3]=read_reg(&h->io,G44_COUNTERS+16*i+12);
    /* The write-side ABI has no WREADY event count or byte enables.
     * Report 128-bit read transfers plus a write-valid upper bound. */
    s->dma_bytes=16*(uint64_t)s->counters[3][1];
    for(unsigned i=0;i<3;i++){
        const uint64_t valid=s->counters[i][1],stall=s->counters[i][2];
        if(stall<=valid) s->dma_bytes+=16*(uint64_t)(valid-stall);
    }
}

static int hw_report(void *ctx,double prefill_ms)
{
    struct hardware *h=ctx;
    return report_json(h->json,&h->io,prefill_ms,h->official.control.switches-h->switches_at_turn,
                       h->device.position,h->mhz);
}

struct mock {
    const struct chat_bpe *bpe;
    struct chat_stats stats;
    uint32_t answer[64];
    unsigned prefill,used,count;
};

static int mock_begin(void *ctx,const uint8_t *s,size_t n,unsigned prefill)
{
    struct mock *m=ctx;
    memset(&m->stats,0,sizeof(m->stats));
    m->prefill=prefill;
    m->used=0;
    int utf=0;
    for(size_t i=0;i<n;i++) if(s[i]>=128) utf=1;
    const char *answer=utf?"你好！这是 Gen3 离线自检。":"Hello! This is a Gen3 offline check.";
    size_t count;
    if(chat_bpe_encode(m->bpe,(const uint8_t *)answer,strlen(answer),0,m->answer,64,&count)) return -1;
    m->count=(unsigned)count;
    return 0;
}

static int mock_step(void *ctx,uint32_t token,uint32_t *next)
{
    struct mock *m=ctx;
    (void)token;
    *next=CHAT_IM_END;
    if(m->prefill) m->prefill--;
    if(!m->prefill && m->used<m->count) *next=m->answer[m->used++];
    m->stats.wall+=6536461;
    m->stats.counters[5][0]+=2319330;
    m->stats.counters[5][1]+=317186;
    m->stats.counters[5][2]+=162800;
    m->stats.counters[4][0]+=135000;
    m->stats.counters[0][3]=16;
    m->stats.counters[1][3]=16;
    m->stats.counters[2][3]=16;
    m->stats.counters[3][2]+=2400;
    m->stats.dma_bytes+=448565744;
    return 0;
}

static int mock_prefill(void *ctx,const uint32_t *tokens,unsigned slots,uint32_t *next)
{
    for(unsigned i=0;i<slots;i++) if(mock_step(ctx,tokens[i],next)) return -1;
    return 0;
}

static int mock_batch(void *ctx,uint32_t token,const uint32_t *draft,unsigned count,
                      uint32_t out[4],unsigned *delivered,unsigned *replays)
{
    *replays=0;
    for(unsigned i=0;i<=count;i++){
        uint32_t predicted;
        if(mock_step(ctx,token,&predicted)) return -1;
        out[i]=predicted;
        *delivered=i+1;
        if(i==count) break;
        if(predicted!=draft[i]){ *replays=1;break; }
        token=draft[i];
    }
    return 0;
}

static int mock_official_batch(void *ctx,uint32_t token,const uint32_t *draft,unsigned count,
                               uint32_t out[4],unsigned *delivered,unsigned *replays)
{
    (void)draft;
    if(count!=1 || mock_step(ctx,token,&out[0])) return -1;
    *delivered=1;
    *replays=0;
    if(out[0]==CHAT_EOS || out[0]==CHAT_IM_END) return 0;
    if(mock_step(ctx,out[0],&out[1])) return -1;
    *delivered=2;
    return 0;
}

static int mock_reset(void *ctx)
{
    struct mock *m=ctx;
    m->used=m->count=m->prefill=0;
    return 0;
}

static void mock_measure(void *ctx,struct chat_stats *stats)
{
    *stats=((struct mock *)ctx)->stats;
}

#ifdef CHAT_TEST_BACKEND
/* Test builds only. Send each input to an external register-level simulator. */
struct oracle { FILE *query,*reply; };
static int oracle_begin(void *c,const uint8_t *p,size_t n,unsigned k)
{ (void)c;(void)p;(void)n;(void)k;return 0; }
static int oracle_step(void *c,uint32_t id,uint32_t *next)
{
    struct oracle *o=c;
    return fprintf(o->query,"S %u\n",id)<0 || fflush(o->query) ||
           fscanf(o->reply,"%" SCNu32,next)!=1 ? -1:0;
}
static int oracle_prefill(void *ctx,const uint32_t *tokens,unsigned slots,uint32_t *next)
{
    struct oracle *o=ctx;
    if(fprintf(o->query,"P %u",slots)<0) return -1;
    for(unsigned i=0;i<slots;i++) if(fprintf(o->query," %u",tokens[i])<0) return -1;
    return fputc('\n',o->query)==EOF || fflush(o->query) ||
           fscanf(o->reply,"%" SCNu32,next)!=1 ? -1:0;
}

static int oracle_batch(void *c,uint32_t token,const uint32_t *draft,unsigned count,
                        uint32_t out[4],unsigned *delivered,unsigned *replays)
{
    struct oracle *o=c;
    if(fprintf(o->query,"B %u %u",token,count)<0) return -1;
    for(unsigned i=0;i<count;i++) if(fprintf(o->query," %u",draft[i])<0) return -1;
    if(fputs("\n",o->query)==EOF || fflush(o->query) ||
       fscanf(o->reply,"%u %u",delivered,replays)!=2 || *delivered>count+1) return -1;
    for(unsigned i=0;i<*delivered;i++) if(fscanf(o->reply,"%" SCNu32,&out[i])!=1) return -1;
    return 0;
}

static int oracle_reset(void *c)
{
    struct oracle *o=c;
    unsigned ok;
    return fputs("R\n",o->query)==EOF || fflush(o->query) ||
           fscanf(o->reply,"%u",&ok)!=1 || ok!=1 ? -1:0;
}
static void oracle_measure(void *c,struct chat_stats *s) { (void)c;(void)s; }
#endif

static int chat_args(int argc,char **argv,struct chat_options *o)
{
    *o=(struct chat_options){.hw={.uio="/dev/uio6",.bond="/dev/uio1",
        .mhz=166.665,.poll_limit=40000},.mode="single",.max_new=64};
    for(int i=1;i<argc;i++){
        const char *arg=argv[i];
        if(!strcmp(arg,"--mock")){ o->mock=1;continue; }
        if(i+1==argc) return -1;
        const char *v=argv[++i];
        if(!strcmp(arg,"--uio")) o->hw.uio=v;
        else if(!strcmp(arg,"--bond-uio")) o->hw.bond=v;
        else if(!strcmp(arg,"--cbuf") || !strcmp(arg,"--cbuf-dev")) o->hw.pool=v;
        else if(!strcmp(arg,"--program")) o->hw.program=v;
        else if(!strcmp(arg,"--official-mtp-dir")) o->hw.official_dir=v;
        else if(!strcmp(arg,"--tcm")) o->hw.tcm=v;
        else if(!strcmp(arg,"--w4")) o->hw.w4=v;
        else if(!strcmp(arg,"--meta")) o->hw.meta=v;
        else if(!strcmp(arg,"--aux")) o->hw.aux=v;
        else if(!strcmp(arg,"--tokenizer")) o->tokenizer=v;
        else if(!strcmp(arg,"--plan-mode") && (!strcmp(v,"single") || !strcmp(v,"dual"))) o->mode=v;
        else if(!strcmp(arg,"--think") && (!strcmp(v,"on") || !strcmp(v,"off"))) o->think=!strcmp(v,"on");
        else if(!strcmp(arg,"--telemetry-json")) o->hw.telemetry_json=v;
        else if(!strcmp(arg,"--mtp-mode")){ if(mtp_policy_parse(v,&o->hw.mtp_mode)) return -1; }
        else if(!strcmp(arg,"--draft")){ if(draft_parse(v,&o->hw.draft)) return -1; }
        else if(!strcmp(arg,"--prefill-chunk")){
            if(g44_prefill_option(v,&o->hw.prefill_chunk)) return -1;
        }else if(!strcmp(arg,"--mtp")){
            uint64_t n;
            if(number(v,&n) || n<1 || n>4) return -1;
            o->hw.mtp=(unsigned)n;
        }else if(!strcmp(arg,"--mode") && !strcmp(v,"chat")) continue;
        else if(!strcmp(arg,"--model")){
            if(!strcmp(v,"0.8B")) o->hidden=1024;
            else if(!strcmp(v,"2B")) o->hidden=2048;
            else return -1;
        }else if(!strcmp(arg,"--max-ctx")){
            uint64_t ctx;
            if(number(v,&ctx) || ctx>CHAT_MAX_CONTEXT || !chat_context_supported((unsigned)ctx)) return -1;
            o->max_ctx=(unsigned)ctx;
        }else if(!strcmp(arg,"--p5m2-build")){
            uint64_t build;
            if(number(v,&build) || !build || build>UINT32_MAX) return -1;
            o->hw.p5m2_build=(uint32_t)build;
        }else if(!strcmp(arg,"--freq-mhz")){
            char *end;
            const double mhz=strtod(v,&end);
            if(end==v || *end || !(mhz>=1 && mhz<=2000)) return -1;
            o->hw.mhz=mhz;
        }else if(!strcmp(arg,"--timeout-cycles")){
            uint64_t cycles;
            if(number(v,&cycles) || !cycles || cycles>UINT32_MAX) return -1;
            o->hw.timeout_cycles=(uint32_t)cycles;
        }else if(!strcmp(arg,"--max-new-tokens")){
            uint64_t n;
            if(number(v,&n) || !n || n>CHAT_MAX_NEW) return -1;
            o->max_new=(unsigned)n;
        }else return -1;
    }
    return !o->mock && (!o->hw.program || !o->hw.tcm || !o->hw.w4 || !o->hw.meta || !o->hw.aux)?-1:0;
}

static int default_tokenizer(char *path,size_t cap)
{
    const char *directory=getenv("GEN3_CHAT_DIR");
    char exe[4096];
    const char *path_format="%s/0.8B/tokenizer-qwen35.bin";
    if(!directory || !*directory){
        const ssize_t n=readlink("/proc/self/exe",exe,sizeof(exe)-1);
        if(n<=0 || (size_t)n>=sizeof(exe)-1) return -1;
        exe[n]=0;
        char *slash=strrchr(exe,'/');
        if(!slash) return -1;
        *slash=0;
        directory=exe;
        path_format="%s/../0.8B/tokenizer-qwen35.bin";
    }
    const int n=snprintf(path,cap,path_format,directory);
    return n<0 || (size_t)n>=cap ? -1:0;
}

static uint64_t mock_pool(const struct chat_options *o,unsigned ctx)
{
    const uint64_t models=o->hidden==2048 ? UINT64_C(1089515520) : UINT64_C(458743808);
    uint64_t kv=((uint64_t)6*ctx*KV_RECORD+4095)&~UINT64_C(4095);
    return models+2*kv;
}

static void usage(FILE *out)
{
    fputs("gen3-chat --mode chat [--plan-mode single|dual] [--think off|on] [--max-new-tokens N]\n"
          "          [--mock] [--tokenizer FILE] [--uio DEVICE --bond-uio DEVICE --cbuf DEVICE]\n"
          "          --program G3MC --tcm TCM --w4 W4 --meta SCALE_ZP --aux AUX\n"
          "          [--model 0.8B|2B] [--max-ctx 128|512|1024|2048] [--timeout-cycles N]\n"
          "          [--prefill-chunk auto|1|2|4]\n"
          "          [--mtp 1|2|3|4] [--draft auto|ngram|mtp|off] [--p5m2-build ID] [--official-mtp-dir DIRECTORY]\n"
          "          [--mtp-mode auto|always|off] [--telemetry-json FILE] [--freq-mhz MHz]\n"
          "          Start with --mock to run without a board.\n",out);
}

int main(int argc,char **argv)
{
    struct chat_options o;
    if(argc==2 && !strcmp(argv[1],"--help")){ usage(stdout);return 0; }
    if(chat_args(argc,argv,&o)){ usage(stderr);return 2; }
    char path[4128];
    if(!o.tokenizer){
        if(default_tokenizer(path,sizeof(path))) return 2;
        o.tokenizer=path;
    }
    struct chat_bpe bpe;
    if(chat_bpe_open(&bpe,o.tokenizer)){
        fprintf(stderr,"Cannot load Qwen3.5 tokenizer: %s\n",o.tokenizer);
        return 2;
    }
    struct sigaction stopping={0};
    stopping.sa_handler=stop;
    sigemptyset(&stopping.sa_mask);
    if(setvbuf(stdout,NULL,_IONBF,0) || signal(SIGPIPE,SIG_IGN)==SIG_ERR ||
       sigaction(SIGINT,&stopping,NULL) || sigaction(SIGTERM,&stopping,NULL)){
        chat_bpe_close(&bpe);
        return 2;
    }
    struct hardware h={0};
    struct mock m={.bpe=&bpe};
    struct chat_backend api={0};
    int rc;
    const unsigned mock_ctx=o.max_ctx?o.max_ctx:128u;
#ifdef CHAT_TEST_BACKEND
    const char *q=getenv("CHAT_ORACLE_QUERY"),*r=getenv("CHAT_ORACLE_REPLY");
    if(q && r){
        struct oracle oracle={fdopen(atoi(q),"w"),fdopen(atoi(r),"r")};
        api=(struct chat_backend){&oracle,oracle_step,oracle_reset,oracle_begin,oracle_measure,0,mock_ctx,supported_mtp(o.hw.mtp,G44_CAP_MTP,o.hw.draft),g44_prefill_limit(o.hw.prefill_chunk,G44_CAP_MTP),o.hw.draft==DRAFT_AUTO,oracle_batch,oracle_prefill,0,NULL,NULL};
        rc=!oracle.query || !oracle.reply ? -1:chat_session(&bpe,&api,stdin,stdout,o.max_new,o.think,o.mode);
        if(oracle.query) fclose(oracle.query);
        if(oracle.reply) fclose(oracle.reply);
    }else
#endif
    if(o.mock){
        const int mock_official=o.hw.mtp_mode!=MTP_OFF && o.hw.mtp==2 && o.hw.draft==DRAFT_MTP;
        api=(struct chat_backend){&m,mock_step,mock_reset,mock_begin,mock_measure,mock_pool(&o,mock_ctx),mock_ctx,
                                  o.hw.mtp_mode==MTP_OFF?1:supported_mtp(o.hw.mtp,G44_CAP_MTP,o.hw.draft),g44_prefill_limit(o.hw.prefill_chunk,G44_CAP_MTP),o.hw.draft==DRAFT_AUTO && o.hw.mtp_mode==MTP_AUTO,mock_official?mock_official_batch:mock_batch,mock_prefill,mock_official,NULL,NULL};
        rc=chat_session(&bpe,&api,stdin,stdout,o.max_new,o.think,o.mode);
    }else{
        api=(struct chat_backend){&h,hw_step,hw_reset,hw_begin,hw_measure,0,0,1,1,0,hw_batch,hw_prefill,0,NULL,hw_report};
        rc=hw_open(&h,&api,&o);
        if(!rc) rc=chat_session(&bpe,&api,stdin,stdout,o.max_new,o.think,o.mode);
        if(hw_close(&h)) rc=-1;
    }
    chat_bpe_close(&bpe);
    return rc?1:0;
}
