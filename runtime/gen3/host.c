#include "host.h"

#include <string.h>

static uint32_t u32(const uint8_t *p)
{
    return p[0] | (uint32_t)p[1]<<8 | (uint32_t)p[2]<<16 | (uint32_t)p[3]<<24;
}
static void put32(uint8_t *p,uint32_t x)
{
    for(unsigned i=0;i<4;i++) p[i]=(uint8_t)(x>>(i*8u));
}

int g3_open(struct g3_session *s,uint32_t magic,uint32_t abi,uint32_t caps,uint32_t token)
{
    if (!s || magic!=G3_MAGIC || abi!=G3_ABI || (caps&63u)!=63u || token>=G3_VOCAB) return -1;
    memset(s,0,sizeof(*s));
    s->caps=caps; s->next_token=token;
    return 0;
}

int g3_parse(struct g3_program *p,uint8_t *b,size_t len,uint32_t caps)
{
    if(!p || !b || len<64 || len>G3_MAX_IMAGE || u32(b)!=UINT32_C(0x434d3347)
       || u32(b+4)!=G3_ABI) return -1;
    const uint32_t n=u32(b+8), t=u32(b+12), d=u32(b+16), mt=u32(b+20);
    const uint32_t flags=u32(b+28), m=u32(b+32);
    if(d!=64 || n==0 || n>(G3_MAX_IMAGE-64)/32 || t==0 || t>G3_MAX_IMAGE/16
       || mt!=d+n*32 || mt+t*16!=len || u32(b+24)!=0 || (flags&~7u)
       || m<1 || m>4 || u32(b+36)!=(1u<<m)-1u || (!!(flags&4u)!=(m>1))
       || (flags&1u && !(caps&(1u<<11))) || (flags&2u && !(caps&(1u<<6)))
       || (flags&4u && !(caps&(1u<<7))) || (u32(b+44)&4095u) || (u32(b+48)&63u)) return -1;
    unsigned slots=0;
    for(unsigned i=0;i<n;i++){
        const uint8_t *r=b+d+i*32;
        const unsigned op=r[0], prod=r[3]&15u;
        const uint32_t word=u32(r+4);
        if(op>6 || ((i+1u==n)!=(op==6)) || ((word&65535u)&~slots)
           || (m==3 && r[3]>>4!=7) || word>>28>m ||
           (op==4 && r[1] && (r[1]!=1 || m!=1 || word>>28!=1 || !(caps&G3_CAP_GQA_KV_ONLY)))) return -1;
        if(op!=0 && op!=6) slots|=1u<<prod;
    }
    p->bytes=b; p->size=len; p->commands=n; p->m=m; p->flags=flags;
    return 0;
}

int g3_patch(struct g3_program *p,uint32_t context,unsigned prefix,int cold)
{
    if(!p || !p->bytes || !context || context>32768u || prefix>p->m || (cold && context!=1u)) return -1;
    for(unsigned i=0;i<p->commands;i++){
        uint8_t *r=p->bytes+64+i*32;
        if(r[0]==4 && r[1]==1 && (prefix!=1 || p->m!=1)) return -1;
        if(r[0]==2 || r[0]==4 || r[0]==6){
            uint32_t w=u32(r+4)&~(UINT32_C(0xf6)<<24);
            w|=prefix<<28;
            if(prefix) w|=UINT32_C(1)<<25;
            if(r[0]==2){ r[1]=(uint8_t)!!cold; if(cold) w|=UINT32_C(1)<<26; }
            if(r[0]==4) put32(r+12,context);
            put32(r+4,w);
        }
    }
    return 0;
}

static int execute(struct g3_session *s,struct g3_program *p,const struct g3_transport *b,
                   const uint32_t input[4],unsigned prefix,struct g3_reply *r)
{
    uint16_t epoch=0;
    memset(r,0,sizeof(*r));
    if(g3_patch(p,s->context_tokens+1,prefix,s->context_tokens==0)) return -1;
    if(b->start(b->context,p->bytes,p->size,input,p->m,s->visible_bank^1u,&epoch)
       || b->finish(b->context,r) || r->epoch!=epoch || (s->have_epoch && s->last_epoch==epoch)
       || r->fault || !r->writes_drained || r->prefix!=prefix){
        if(b->cancel_drain(b->context)) s->poisoned=1;
        return -1;
    }
    s->have_epoch=1;
    s->last_epoch=epoch;
    return 0;
}

int g3_decode(struct g3_session *s,struct g3_program *p,const struct g3_transport *b,
              const uint32_t *draft,unsigned count,uint32_t out[4],unsigned *delivered)
{
    uint32_t input[4];
    struct g3_reply t,replay;
    unsigned prefix=1;
    if(delivered) *delivered=0;
    if(!s || !p || !b || !b->start || !b->finish || !b->cancel_drain || !out || !delivered
       || s->poisoned || count>=4 || p->m!=count+1 || (count&&!draft)
       || p->m>32768u || s->context_tokens>32768u-p->m) return -1;
    input[0]=s->next_token;
    for(unsigned i=0;i<count;i++){
        if(draft[i]>=G3_VOCAB) return -1;
        input[i+1]=draft[i];
    }
    if(execute(s,p,b,input,count?0:1,&t)) return -1;
    if(count){
        while(prefix<=count && t.token[prefix-1]==input[prefix]) prefix++;
        if(t.token[prefix-1]>=G3_VOCAB || execute(s,p,b,input,prefix,&replay)) return -1;
        if(replay.token[prefix-1]!=t.token[prefix-1]) {
            if(b->cancel_drain(b->context)) s->poisoned=1;
            return -1;
        }
    }
    if(t.token[prefix-1]>=G3_VOCAB) return -1;
    for(unsigned i=0;i+1<prefix;i++) out[i]=input[i+1];
    out[prefix-1]=t.token[prefix-1];
    s->next_token=out[prefix-1];
    s->visible_bank^=1u;
    s->context_tokens+=prefix;
    *delivered=prefix;
    return 0;
}
