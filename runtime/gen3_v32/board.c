#include "board.h"

#include <string.h>

static uint32_t word(const uint8_t *b)
{
    return b[0] | (uint32_t)b[1]<<8 | (uint32_t)b[2]<<16 | (uint32_t)b[3]<<24;
}
static uint32_t rd(const struct g44_board *b,unsigned r) { return b->io.read(b->io.opaque,r); }
static void wr(const struct g44_board *b,unsigned r,uint32_t v) { b->io.write(b->io.opaque,r,v); }
static void pause_io(const struct g44_board *b) { if(b->io.pause) b->io.pause(b->io.opaque); }
static unsigned bank_word(unsigned bank) { return bank==0?10u:5u; }
static int ready(const struct g44_board *b)
{
    return (rd(b,G44_STATUS)&(G44_IDLE|G44_RUNNING|G44_ALL_B))==(G44_IDLE|G44_ALL_B);
}

int g44_open(struct g44_board *b,const struct g44_io *io,const struct g44_span regions[G44_REGIONS],
             uint32_t hidden,uint32_t max_ctx,uint32_t timeout,uint32_t polls,uint32_t token)
{
    if(!b || !io || !io->read || !io->write || !io->stage || !polls ||
       (hidden!=1024 && hidden!=2048) || !max_ctx || max_ctx>32768u || token>=G3_VOCAB)
        return -1;
    memset(b,0,sizeof(*b));
    b->io=*io;
    if(rd(b,G44_MAGIC)!=G3_MAGIC || rd(b,G44_VERSION)!=G44_ABI ||
       (rd(b,G44_CAPS)&63u)!=63u || !ready(b))
        return -1;
    static const unsigned align[G44_REGIONS]={4096,64,64,4096,4096,4096,4096,64};
    for(unsigned i=0;i<G44_REGIONS;i++){
        const uint64_t start=regions[i].addr, length=regions[i].size;
        if(i==G44_FP16 && !start && !length) continue;
        if(!start || !length || start%align[i] || start>UINT64_MAX-length) return -1;
        for(unsigned j=0;j<i;j++){
            if(start<regions[j].addr+regions[j].size && regions[j].addr<start+length)
                return -1;
        }
    }
    if(regions[G44_STATE0].size<(uint64_t)18*(1048576+73728) ||
       regions[G44_STATE1].size!=regions[G44_STATE0].size ||
       regions[G44_KV0].size<(uint64_t)6*1088*max_ctx ||
       regions[G44_KV1].size!=regions[G44_KV0].size)
        return -1;
    memcpy(b->regions,regions,sizeof(b->regions));
    b->caps=rd(b,G44_CAPS);
    b->timeout_cycles=timeout;
    b->poll_limit=polls;
    b->max_ctx=max_ctx;
    b->hidden_dim=hidden;
    b->kv_layers=6;
    b->next=token;
    b->epoch=(uint16_t)rd(b,G44_EPOCH);
    return 0;
}

int g44_parse(struct g3_program *p,uint8_t *raw,size_t len,uint32_t caps)
{
    if(!raw || len<64) return -1;
    /* v3.2 preserves the wire layout, including legal minor=1 headers. */
    const uint8_t minor=raw[4];
    if(minor!=1 && minor!=2) return -1;
    raw[4]=1;
    const int result=g3_parse(p,raw,len,caps);
    raw[4]=minor;
    if(result) return result;
    /* Section 7 overrides zero bases only. The board kit owns all base words. */
    for(unsigned addr=40;addr<64;addr+=4) if(word(raw+addr)) return -1;
    return 0;
}

int g44_load_tcm(struct g44_board *b,const uint8_t *image,size_t size)
{
    if(!b || b->poisoned || !image || size>16384 || size%4 || !ready(b)) return -1;
    for(size_t i=0;i<size;i+=4) wr(b,G44_TCM+(unsigned)i,word(image+i));
    return 0;
}

static int cancel(struct g44_board *b)
{
    const uint32_t mask=G44_RUNNING|G44_IDLE|G44_ALL_B;
    const uint32_t drained=G44_IDLE|G44_ALL_B;
    if((rd(b,G44_STATUS)&mask)==drained) return -1;
    wr(b,G44_CTRL,G44_CANCEL);
    for(uint32_t i=0;i<b->poll_limit;i++){
        const uint32_t status=rd(b,G44_STATUS);
        if((status&mask)==drained) return -1;
        pause_io(b);
    }
    b->poisoned=1;
    return -1;
}

static void write_addr(const struct g44_board *b,unsigned reg,uint64_t addr)
{
    wr(b,reg,(uint32_t)addr);
    wr(b,reg+4,(uint32_t)(addr>>32));
}

static void inject(const struct g44_board *b)
{
    const unsigned bank=b->bank;
    const unsigned order[G44_REGIONS]={G44_W4,G44_META,G44_AUX,
        G44_STATE0+bank,G44_STATE0+(bank^1u),G44_KV0+bank,G44_KV0+(bank^1u),G44_FP16};
    for(unsigned i=0;i<G44_REGIONS;i++) write_addr(b,G44_BASE+8*i,b->regions[order[i]].addr);
}

static int mailbox(struct g44_board *b,unsigned m,unsigned prefix,int head,struct g44_mail *out)
{
    const unsigned expect=(unsigned)b->epoch&255u;
    const unsigned valid=(1u<<m)-1u;
    for(uint32_t i=0;i<b->poll_limit;i++){
        const uint32_t status=rd(b,G44_STATUS);
        if((status&G44_FAULT) || rd(b,G44_ERROR)) return cancel(b);
        if((status&(G44_RUNNING|G44_DONE|G44_ALL_B))==(G44_DONE|G44_ALL_B)){
            const uint32_t header=rd(b,G44_MBX);
            if((status>>8&255u)!=expect || (status>>16&255u)!=prefix) return cancel(b);
            if(head && (!(header&G44_MAIL_READY) || (header>>8&255u)!=expect ||
                        (header>>16&15u)!=prefix || (header&255u)!=valid)) return cancel(b);
            memset(out,0,sizeof(*out));
            out->header=header;
            const uint32_t lo=rd(b,G44_CYCLES);
            const uint32_t hi=rd(b,G44_CYCLES+4);
            out->cycles=lo | (uint64_t)hi<<32;
            if(head) for(unsigned j=0;j<4;j++){
                const unsigned base=G44_SLOTS+j*16;
                out->slot[j]=(struct g44_slot){rd(b,base),rd(b,base+4),rd(b,base+8),rd(b,base+12)};
            }
            if(header&G44_MAIL_TOP16) for(unsigned j=0;j<16;j++){
                out->top_ids[j]=rd(b,G44_TOP_IDS+4*j);
                out->top_scores[j]=rd(b,G44_TOP_SCORES+4*j);
            }
            for(unsigned j=0;j<6;j++) for(unsigned k=0;k<4;k++)
                out->counters[j][k]=rd(b,G44_COUNTERS+16*j+4*k);
            if(rd(b,G44_STATUS)!=status || rd(b,G44_MBX)!=header)
                return cancel(b);
            return 0;
        }
        pause_io(b);
    }
    return cancel(b);
}

uint32_t g49_timeout(uint32_t override,uint32_t history,unsigned slots)
{
    if(override) return override;
    const uint64_t cycles=UINT64_C(300000000)+UINT64_C(80000)*history*slots;
    return cycles>UINT32_MAX?UINT32_MAX:(uint32_t)cycles;
}

void g49_account(struct g49_ledger *ledger,const uint32_t *before,
                 const struct g44_mail *mail,enum g49_role role)
{
    for(unsigned i=0;i<6;i++) for(unsigned j=0;j<4;j++){
        const uint32_t after=mail->counters[i][j];
        if(i<3 && j==3) ledger->counters[i][j]=after; /* HP high-water mark */
        else ledger->counters[i][j]+=(uint32_t)(after-before[4*i+j]);
    }
    ledger->cycles[role]+=mail->cycles;
    ledger->jobs++;
}

static int run_case(struct g44_board *b,struct g3_program *p,const uint32_t *input,
                    unsigned prefix,unsigned head,unsigned reply,uint32_t history,
                    g44_arm_fn arm,void *ctx,struct g44_mail *out)
{
    if(!b || !p || !out || !input || b->poisoned || !ready(b) ||
       !p->m || p->m>4 || prefix>p->m ||
       (p->m>1 && !(b->caps&G44_CAP_MTP)) ||
       p->m>b->max_ctx || b->position>b->max_ctx-p->m ||
       ((p->flags&2u) && !b->regions[G44_FP16].addr))
        return -1;
    if(history>b->position || g3_patch(p,history+1,prefix,b->position==0)) return -1;
    if(p->m>1){
        /* Match the P5 signed fixture: v3.2 image and host-owned commit
         * fields for DNE/GQA/BARRIER. The dispatcher injects EPOCH_CFG. */
        p->bytes[4]=2;
        for(unsigned i=0;i<p->commands;i++){
            uint8_t *record=p->bytes+64+i*32;
            if(record[0]==2 || record[0]==4 || record[0]==6) record[7]&=0x0d;
        }
    }
    const uint64_t start=b->clock_ns?b->clock_ns():0;
    if(b->io.stage(b->io.opaque,input,p->m,b->position,prefix?b->bank:2u)) return -1;
    if(g44_load_tcm(b,p->bytes,p->size)) return -1;
    b->epoch++;
    inject(b);
    wr(b,G44_EPOCH,b->epoch|prefix<<16|p->m<<20|((1u<<p->m)-1u)<<24|
                  ((p->flags&2u)?1u<<28:0)|((p->flags&1u)?1u<<29:0)|
                  (!b->position?1u<<30:0));
    wr(b,G44_SEQ,b->position);
    wr(b,G44_CONTEXT,history);
    wr(b,G44_BANK,bank_word(b->bank));
    const uint32_t timeout=g49_timeout(b->timeout_cycles,history,p->m);
    wr(b,G44_TIMEOUT,timeout);
    if(arm && arm(ctx)) return -1;
    uint32_t before[24];
    if(b->ledger) for(unsigned i=0;i<24;i++) before[i]=rd(b,G44_COUNTERS+4*i);
    wr(b,G44_CTRL,G44_START);
    const uint32_t original=b->poll_limit;
    /* The Linux polling delay is 50 us at the signed tile frequency. */
    if(!b->timeout_cycles && b->poll_limit<timeout/8333u+1000u)
        b->poll_limit=timeout/8333u+1000u;
    const int result=mailbox(b,p->m,reply,(int)head,out);
    b->poll_limit=original;
    if(!result && b->ledger){
        g49_account(b->ledger,before,out,b->role);
        if(b->clock_ns) b->ledger->elapsed_ns[b->role]+=b->clock_ns()-start;
    }
    return result;
}

int g44_case_ex(struct g44_board *b,struct g3_program *p,const uint32_t *input,
                unsigned prefix,unsigned head,unsigned reply,g44_arm_fn arm,void *ctx,
                struct g44_mail *out)
{
    return b?run_case(b,p,input,prefix,head,reply,b->position,arm,ctx,out):-1;
}

int g44_companion(struct g44_board *b,struct g3_program *p,uint32_t token,
                  int head,uint32_t history,struct g44_mail *out)
{
    if(!b || !p || p->m!=1 || !b->position || history>=b->position ||
       token>=G3_VOCAB) return -1;
    return run_case(b,p,&token,1,(unsigned)!!head,1,history,NULL,NULL,out);
}

int g50_publish_kv(struct g44_board *b,const struct g44_mail *mail)
{
    if(!b || !mail || !(b->caps&G3_CAP_GQA_KV_ONLY) || b->poisoned) return -1;
    const uint32_t status=rd(b,G44_STATUS);
    const uint32_t drained=G44_IDLE|G44_DONE|G44_ALL_B;
    const unsigned original=bank_word(b->bank);
    if((status&(drained|G44_RUNNING|G44_FAULT))!=drained ||
       ((status>>8)&255u)!=(b->epoch&255u) || ((status>>16)&255u)!=1 ||
       rd(b,G44_MBX)!=mail->header || rd(b,G44_ERROR) || rd(b,G44_BANK)!=original)
        return cancel(b);
    /* Publishing a companion cache cannot swap the target DN/Conv pair. */
    wr(b,G44_BANK,original^12u);
    if(rd(b,G44_BANK)!=(original^12u) || rd(b,G44_ERROR)){
        b->poisoned=1;
        return -1;
    }
    return 0;
}

int g44_case(struct g44_board *b,struct g3_program *p,const uint32_t *input,
             unsigned prefix,unsigned head,struct g44_mail *out)
{
    return g44_case_ex(b,p,input,prefix,head,prefix,NULL,NULL,out);
}

static int publish(struct g44_board *b,unsigned prefix,const struct g44_mail *m)
{
    const unsigned epoch=(unsigned)b->epoch&255u;
    const uint32_t status=rd(b,G44_STATUS);
    const uint32_t expected=G44_DONE|G44_ALL_B;
    if(!prefix || (status&(expected|G44_RUNNING|G44_FAULT))!=expected ||
       (status>>8&255u)!=epoch || (status>>16&255u)!=prefix ||
       !(m->header&G44_MAIL_READY) || rd(b,G44_MBX)!=m->header ||
       rd(b,G44_BANK)!=bank_word(b->bank) || rd(b,G44_ERROR)) return cancel(b);
    wr(b,G44_CTRL,G44_SWAP);
    if(rd(b,G44_BANK)!=bank_word(b->bank^1u) || rd(b,G44_ERROR)) {
        /* Publication is now ambiguous: require a fresh session. */
        b->poisoned=1;
        return -1;
    }
    b->bank^=1u;
    b->position+=prefix;
    return 0;
}

static uint32_t selected(const struct g3_program *p,const struct g44_mail *m,unsigned i)
{
    return p->flags&2u ? m->slot[i].fp16 : m->slot[i].token;
}

unsigned g44_prefill_slots(unsigned maximum,unsigned remaining)
{
    if(maximum==4 && remaining>=4) return 4;
    return maximum>=2 && remaining>=2?2:1;
}

int g44_prefill_option(const char *value,unsigned *out)
{
    if(!strcmp(value,"auto")) *out=0;
    else if(!strcmp(value,"1") || !strcmp(value,"2") || !strcmp(value,"4"))
        *out=(unsigned)(value[0]-'0');
    else return -1;
    return 0;
}

unsigned g44_prefill_limit(unsigned requested,uint32_t caps)
{
    return caps&G44_CAP_MTP ? (requested?requested:4u) : 1u;
}

int g44_prefill(struct g44_board *b,struct g3_program *p,const uint32_t *input,
                uint32_t *next,struct g44_mail *mail)
{
    if(!b || !p || !input || !next || !mail || !p->m || p->m>4) return -1;
    for(unsigned i=0;i<p->m;i++) if(input[i]>=G3_VOCAB) return -1;
    if(g44_case(b,p,input,p->m,1,mail)) return -1;
    if((p->flags&2u) && !(mail->header&G44_MAIL_TOP16)) return cancel(b);
    const uint32_t prediction=selected(p,mail,p->m-1);
    if(prediction>=G3_VOCAB) return cancel(b);
    if(publish(b,p->m,mail)) return -1;
    *next=b->next=prediction;
    return 0;
}

int g44_step(struct g44_board *b,struct g3_program *p,const uint32_t *draft,unsigned count,
             uint32_t out[4],unsigned *delivered,struct g44_mail *mail)
{
    uint32_t input[4];
    unsigned prefix=1;
    if(delivered) *delivered=0;
    if(!b || !p || !out || !delivered || !mail || count>=4 || p->m!=count+1 ||
       (count&&!draft)) return -1;
    input[0]=b->next;
    for(unsigned i=0;i<count;i++){
        if(draft[i]>=G3_VOCAB) return -1;
        input[i+1]=draft[i];
    }
    if(g44_case(b,p,input,count?0:1,1,mail)) return -1;
    if(p->flags&2u && !(mail->header&G44_MAIL_TOP16)) return cancel(b);
    struct g44_mail committed=*mail;
    if(count){
        while(prefix<=count && selected(p,mail,prefix-1)==input[prefix]) prefix++;
        if(selected(p,mail,prefix-1)>=G3_VOCAB ||
           g44_case(b,p,input,prefix,1,&committed)) return -1;
        for(unsigned i=0;i<prefix;i++) if(selected(p,&committed,i)!=selected(p,mail,i))
            return cancel(b);
    }
    const uint32_t token=selected(p,&committed,prefix-1);
    if((p->flags&2u) && !(committed.header&G44_MAIL_TOP16)) return cancel(b);
    if(token>=G3_VOCAB) return cancel(b);
    if(publish(b,prefix,&committed)) return -1;
    for(unsigned i=1;i<prefix;i++) out[i-1]=input[i];
    out[prefix-1]=token;
    b->next=token;
    *delivered=prefix;
    *mail=committed;
    return 0;
}

int g44_optimistic(struct g44_board *b,struct g3_program *const plans[5],const uint32_t *draft,
                   unsigned count,uint32_t out[4],unsigned *delivered,unsigned *replays,
                   struct g44_mail *mail)
{
    if(!b || !plans || !out || !delivered || !replays || !mail || count>3 || (count&&!draft))
        return -1;
    *delivered=*replays=0;
    const unsigned m=count+1;
    if(m>1 && !(b->caps&G44_CAP_MTP)) return -1;
    if(!plans[m]) return -1;
    /* Validate every replay size before the first, shadow-only job. */
    for(unsigned i=1;i<=m;i++)
        if(!plans[i] || plans[i]->m!=i || (plans[i]->flags&3u)!=(plans[m]->flags&3u))
            return -1;
    uint32_t input[4]={b->next};
    for(unsigned i=0;i<count;i++){
        if(draft[i]>=G3_VOCAB) return -1;
        input[i+1]=draft[i];
    }
    if(g44_case(b,plans[m],input,m,1,mail)) return -1;
    if((plans[m]->flags&2u) && !(mail->header&G44_MAIL_TOP16)) return cancel(b);
    unsigned k=1;
    while(k<m && selected(plans[m],mail,k-1)==input[k]) k++;
    const uint32_t next=selected(plans[m],mail,k-1);
    if(next>=G3_VOCAB) return cancel(b);
    if(k<m){
        struct g44_mail replay;
        if(g44_case(b,plans[k],input,k,1,&replay)) return -1;
        if((plans[k]->flags&2u) && !(replay.header&G44_MAIL_TOP16)) return cancel(b);
        for(unsigned i=0;i<k;i++)
            if(selected(plans[k],&replay,i)!=selected(plans[m],mail,i)) return cancel(b);
        replay.cycles+=mail->cycles;
        *mail=replay;
        *replays=1;
    }
    if(publish(b,k,mail)) return -1;
    for(unsigned i=1;i<k;i++) out[i-1]=input[i];
    out[k-1]=b->next=next;
    *delivered=k;
    return 0;
}
