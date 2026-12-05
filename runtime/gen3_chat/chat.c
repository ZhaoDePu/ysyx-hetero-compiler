#define _POSIX_C_SOURCE 200809L
#include "chat.h"

#include <inttypes.h>
#include <string.h>
#include <time.h>

#define CHAT_CONTEXT 128u
#define INPUT_BYTES 16384u

struct app {
    const struct chat_bpe *bpe;
    struct chat_backend *backend;
    FILE *out;
    unsigned pos, max_new;
    int think;
    const char *mode;
};

static double now(void)
{
    struct timespec t;
    if(clock_gettime(CLOCK_MONOTONIC,&t)) return 0.0;
    return (double)t.tv_sec+(double)t.tv_nsec*1e-9;
}

static int send_text(FILE *o,const char *s)
{
    return fputs(s,o)==EOF || fflush(o)==EOF ? -1:0;
}

static int emit(void *ctx,const uint8_t *s,size_t n)
{
    FILE *o=ctx;
    return fwrite(s,1,n,o)!=n || fflush(o)==EOF ? -1:0;
}

static int push(struct app *a,uint32_t in,uint32_t *out)
{
    if(a->pos>=a->backend->limit || a->backend->step(a->backend->ctx,in,out)) return -1;
    a->pos++;
    return 0;
}

static int prompt_tokens(struct app *a,const uint8_t *input,size_t len,uint32_t *ids,size_t *n)
{
    static const char prefix[]="<|im_start|>";
    static const char role[]="user\n";
    uint8_t user[sizeof(role)-1+INPUT_BYTES];
    memcpy(user,role,sizeof(role)-1);
    memcpy(user+sizeof(role)-1,input,len);
    static const char suffix[]="<|im_end|>\n<|im_start|>assistant\n";
    static const char no_think[]="<think>\n\n</think>\n";
    static const uint8_t newline[]="\n";
    const uint8_t *chunks[]={newline,(const uint8_t *)prefix,user,
                             (const uint8_t *)suffix,(const uint8_t *)no_think};
    const size_t sizes[]={1,sizeof(prefix)-1,len+sizeof(role)-1,sizeof(suffix)-1,sizeof(no_think)-1};
    *n=0;
    for(unsigned i=a->pos?0u:1u;i<(a->think?4u:5u);i++){
        size_t written;
        const int rc=chat_bpe_encode(a->bpe,chunks[i],sizes[i],i!=2,ids+*n,CHAT_CONTEXT-*n,&written);
        if(rc) return rc;
        *n+=written;
    }
    return 0;
}

static int telemetry(struct app *a,unsigned tokens,double prefill,double decode)
{
    struct chat_stats s={0};
    a->backend->measure(a->backend->ctx,&s);
    const uint32_t tc=s.counters[5][0],dne=s.counters[5][1],gqa=s.counters[5][2];
    const double tps=decode>0?(double)tokens/decode:0;
    if(fprintf(a->out,"prefill %.2f ms, decode %.3f tok/s (%u tokens, gen3-%s-m1)\n"
               "z15 wall=%" PRIu64 " npu_attn=%u vpu=%u gpu=%u dma_bytes=%" PRIu64
               " ddr_high_water=%" PRIu64 " ERROR=%u\n"
               "gen3 perf wall=%" PRIu64 " tc=%u dne=%u vpu_gqa=%u wse_hol=%u hp0=%u hp1=%u"
               " hp3=%u axi_b=%u pos=%u ctx=%u mode=%s\n",
               prefill*1000,tps,tokens,a->mode,s.wall,gqa,dne,tc,s.dma_bytes,
               a->backend->pool_bytes,s.error,s.wall,tc,dne,gqa,s.counters[4][0],
               s.counters[0][3],s.counters[1][3],s.counters[2][3],s.counters[3][2],
               a->pos,a->backend->limit,a->mode)<0) return -1;
    return fflush(a->out);
}

static int turn(struct app *a,const uint8_t *s,size_t len)
{
    uint32_t ids[CHAT_CONTEXT],next=CHAT_EOS;
    size_t n=0;
    const int encoded=prompt_tokens(a,s,len,ids,&n);
    if(encoded<0) return -1;
    const unsigned room=a->backend->limit-a->pos;
    /* Reserve one content token and a turn terminator before touching hardware. */
    if(encoded || room<2 || n>room-2){
        if(a->backend->begin(a->backend->ctx,s,len,0) ||
           send_text(a->out,"Context full or prompt too long. Use /reset to start a new conversation.\n"))
            return -1;
        return telemetry(a,0,0,0);
    }
    unsigned budget=room-(unsigned)n-1;
    if(budget>a->max_new) budget=a->max_new;
    if(a->backend->begin(a->backend->ctx,s,len,(unsigned)n)) return -1;
    const double start=now();
    unsigned written=0;
    int rc=0;
    struct chat_utf8 utf8={0};
    for(size_t i=0;i<n && !rc;i++) rc=push(a,ids[i],&next);
    const double decode_start=now();
    while(!rc && written<budget && next!=CHAT_EOS && next!=CHAT_IM_END){
        const uint32_t token=next;
        size_t size;
        const uint8_t *value=chat_bpe_token(a->bpe,token,&size);
        if(!value || (!chat_bpe_special(a->bpe,token) &&
            chat_utf8_feed(&utf8,value,size,emit,a->out))) { rc=-1;break; }
        written++;
        rc=push(a,token,&next);
    }
    /* Feed a single ChatML terminator even when the model chose EOS or the UI capped the turn. */
    if(!rc) rc=push(a,CHAT_IM_END,&next);
    const double end=now();
    if(chat_utf8_finish(&utf8,emit,a->out) || send_text(a->out,"\n") ||
       telemetry(a,written,decode_start-start,end-decode_start)) return -1;
    return rc;
}

int chat_session(const struct chat_bpe *bpe,struct chat_backend *backend,FILE *in,FILE *out,
                 unsigned max_new,int think,const char *mode)
{
    if(!backend->limit || backend->limit>CHAT_CONTEXT || !max_new || max_new>CHAT_CONTEXT)
        return -1;
    struct app a={bpe,backend,out,0,max_new,think,mode};
    for(;;){
        uint8_t input[INPUT_BYTES];
        size_t len=0;
        int c,overflow=0;
        if(send_text(out,"user> ")) return -1;
        while((c=fgetc(in))!=EOF && c!='\n'){
            if(len==sizeof(input)) overflow=1;
            else input[len++]=(uint8_t)c;
        }
        if(c==EOF && (ferror(in) || (!len && !overflow))) return ferror(in)?-1:0;
        if(len && input[len-1]=='\r') len--;
        if(!overflow && len==5 && !memcmp(input,"/quit",5)) return 0;
        /* Echo-free transports still need a line boundary after the prompt. */
        if(send_text(out,"\n")) return -1;
        if(!overflow && len==6 && !memcmp(input,"/reset",6)){
            if(backend->reset(backend->ctx)) return -1;
            a.pos=0;
        }else if(overflow){
            if(backend->begin(backend->ctx,input,len,0) ||
               send_text(out,"Input too long. Use a shorter prompt.\n") || telemetry(&a,0,0,0)) return -1;
        }else if(memchr(input,0,len) || !chat_utf8_valid(input,len)){
            if(send_text(out,"Invalid UTF-8 input rejected\n")) return -1;
        }else if(turn(&a,input,len)) return -1;
    }
}
