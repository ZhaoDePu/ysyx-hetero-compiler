#define _POSIX_C_SOURCE 200809L
#include "chat.h"
#include "../gen3_v32/draft.h"
#include "../gen3_v32/board.h"

#include <inttypes.h>
#include <string.h>
#include <time.h>

#define INPUT_BYTES 16384u

struct app {
    const struct chat_bpe *bpe;
    struct chat_backend *backend;
    FILE *out;
    unsigned pos, max_new;
    int think;
    const char *mode;
    uint32_t history[CHAT_MAX_CONTEXT];
    unsigned rounds, accepted, replays;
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
    a->history[a->pos++]=in;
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
        const int rc=chat_bpe_encode(a->bpe,chunks[i],sizes[i],i!=2,ids+*n,a->backend->limit-a->pos-*n,&written);
        if(rc) return rc;
        *n+=written;
    }
    return 0;
}

static int telemetry(struct app *a,unsigned tokens,double prefill,double decode)
{
    struct chat_stats s={0};
    a->backend->measure(a->backend->ctx,&s);
    const uint64_t tc=s.counters[5][0],dne=s.counters[5][1],gqa=s.counters[5][2];
    const double tps=decode>0?(double)tokens/decode:0;
    if(fprintf(a->out,"prefill %.2f ms, decode %.3f tok/s (%u tokens, gen3-%s-m1)\n"
               "z15 wall=%" PRIu64 " npu_attn=%" PRIu64 " vpu=%" PRIu64 " gpu=%" PRIu64 " dma_bytes=%" PRIu64
               " ddr_high_water=%" PRIu64 " ERROR=%u\n"
               "gen3 perf wall=%" PRIu64 " tc=%" PRIu64 " dne=%" PRIu64 " vpu_gqa=%" PRIu64
               " wse_hol=%" PRIu64 " hp0=%" PRIu64 " hp1=%" PRIu64 " hp3=%" PRIu64
               " axi_b=%" PRIu64 " pos=%u ctx=%u mode=%s",
               prefill*1000,tps,tokens,a->mode,s.wall,gqa,dne,tc,s.dma_bytes,
               a->backend->pool_bytes,s.error,s.wall,tc,dne,gqa,s.counters[4][0],
               s.counters[0][3],s.counters[1][3],s.counters[2][3],s.counters[3][2],
               a->pos,a->backend->limit,a->mode)<0) return -1;
    if(a->backend->mtp>1 &&
       fprintf(a->out," mtp_m=%u mtp_draft=%s mtp_rounds=%u mtp_accepted=%u mtp_tau=%.2f mtp_replays=%u",
               a->backend->mtp,a->backend->official?"mtp":"ngram",a->rounds,a->accepted,
               a->rounds?(double)a->accepted/a->rounds:0.0,a->replays)<0) return -1;
    if(a->backend->prefill_chunk>1 &&
       fprintf(a->out," prefill_chunk=%u",a->backend->prefill_chunk)<0) return -1;
    return send_text(a->out,"\n") || (a->backend->report && a->backend->report(a->backend->ctx,prefill*1000));
}

static int turn(struct app *a,const uint8_t *s,size_t len)
{
    uint32_t *ids=a->history+a->pos,next=CHAT_EOS;
    a->rounds=a->accepted=a->replays=0;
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
    for(size_t i=0;i<n && !rc;){
        const unsigned slots=g44_prefill_slots(a->backend->prefill_chunk,(unsigned)(n-i));
        if(slots==1) rc=push(a,ids[i],&next);
        else if(!a->backend->prefill) rc=-1;
        else {
            rc=a->backend->prefill(a->backend->ctx,ids+i,slots,&next);
            if(!rc) a->pos+=slots; /* The prompt is already in history. */
        }
        i+=slots;
    }
    const double decode_start=now();
    double single_seconds=0;
    unsigned singles=0;
    double speculative_seconds=0;
    int pause_speculation=0;
    while(!rc && written<budget && next!=CHAT_EOS && next!=CHAT_IM_END){
        const uint32_t token=next;
        uint32_t draft[3],result[4];
        unsigned granted=1,replays=0,count=0;
        size_t size;
        const uint8_t *value=chat_bpe_token(a->bpe,token,&size);
        if(!value || (!chat_bpe_special(a->bpe,token) &&
            chat_utf8_feed(&utf8,value,size,emit,a->out))) { rc=-1;break; }
        unsigned m=a->backend->mtp;
        if(m>budget-written) m=budget-written;
        if(m>1 && !pause_speculation)
            count=a->backend->official?1:draft_ngram(a->history,a->pos,token,draft,m-1);
        written++;
        if(!count){
            const double one=now();
            rc=push(a,token,&next);
            single_seconds+=(now()-one-single_seconds)/++singles;
            continue;
        }
        const double verify_start=now();
        if(!a->backend->batch || a->backend->batch(a->backend->ctx,token,draft,count,result,
                                                    &granted,&replays) ||
           !granted || granted>count+1){ rc=-1;break; }
        a->history[a->pos++]=token;
        for(unsigned i=1;i<granted;i++){
            const uint32_t accepted=result[i-1];
            a->history[a->pos++]=accepted;
            value=chat_bpe_token(a->bpe,accepted,&size);
            if(!value || (!chat_bpe_special(a->bpe,accepted) &&
               chat_utf8_feed(&utf8,value,size,emit,a->out))){rc=-1;break;}
            written++;
        }
        next=result[granted-1];
        if(!a->backend->last_spec || *a->backend->last_spec){
            a->rounds++;
            a->accepted+=granted;
            a->replays+=replays;
            speculative_seconds+=now()-verify_start;
        }
        if(a->backend->tune_mtp && single_seconds>0 &&
           speculative_seconds>a->accepted*single_seconds)
            pause_speculation=1;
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
    if(!chat_context_supported(backend->limit) || !max_new || max_new>CHAT_MAX_NEW)
        return -1;
    struct app a={.bpe=bpe,.backend=backend,.out=out,.max_new=max_new,.think=think,.mode=mode};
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
