#include "pfx.h"

static uint32_t rd(const struct g44_board *b,unsigned r) {return b->io.read(b->io.opaque,r);}
static void wr(const struct g44_board *b,unsigned r,uint32_t v) {b->io.write(b->io.opaque,r,v);}
static void put(uint8_t *p,uint64_t v,unsigned n)
{
    for(unsigned i=0;i<n;i++) p[i]=(uint8_t)(v>>(8*i));
}

int g48_enabled(uint32_t caps,uint32_t actual,uint32_t expected,unsigned m)
{
    return (caps&G48_CAPS)==G48_CAPS && expected && actual==expected && m==2;
}

int g48_open(struct g48_pfx *p,struct g44_board *b,const struct g44_span banks[3],
             uint64_t page,int (*store)(void *,const uint8_t[64]),void *ctx)
{
    const uint64_t end=UINT64_C(1)<<49;
    if(!p || !b || !banks || !store || !page || (page&63u) || page>end-64 || (b->caps&G48_CAPS)!=G48_CAPS ||
       banks[0].size>UINT32_MAX || !banks[0].size || banks[0].size%4096) return -1;
    for(unsigned i=0;i<3;i++){
        const uint64_t start=banks[i].addr, size=banks[i].size;
        if(!start || start%4096 || size!=banks[0].size || start>end-size ||
           (start<page+64 && page<start+size)) return -1;
        for(unsigned j=0;j<i;j++)
            if(start<banks[j].addr+banks[j].size && banks[j].addr<start+size) return -1;
    }
    *p=(struct g48_pfx){.banks={banks[0],banks[1],banks[2]},.descriptor=page,.store=store,
                        .opaque=ctx,.cookie=rd(b,G48_REQ_COOKIE)};
    return 0;
}

void g48_map_target(const struct g48_pfx *p,struct g44_board *b)
{
    b->regions[G44_STATE0+b->bank]=p->banks[p->active];
    b->regions[G44_STATE0+(b->bank^1u)]=p->banks[(p->active+1u)%3u];
}
void g48_legacy_published(struct g48_pfx *p) {p->active=(p->active+1u)%3u;}

struct arm {
    struct g48_pfx *p;
    struct g44_board *b;
    int armed;
};

static int arm_verify(void *raw)
{
    struct arm *a=raw;
    struct g48_pfx *p=a->p;
    struct g44_board *b=a->b;
    uint8_t desc[64]={'P','F','X','1'};
    if(p->cookie==UINT32_MAX || (rd(b,G48_STATUS)&(G48_PENDING|G48_PFX_FAULT))) return -1;
    put(desc+4,1,4);
    put(desc+8,2,4);
    put(desc+12,p->banks[0].size,4);
    put(desc+16,p->banks[(p->active+2u)%3u].addr,8);
    put(desc+24,p->banks[(p->active+1u)%3u].addr,8);
    put(desc+48,b->position,4);
    put(desc+52,b->max_ctx,4);
    if(p->store(p->opaque,desc)) return -1;
    p->cookie++;
    wr(b,G48_REQ_COOKIE,p->cookie);
    wr(b,G48_DESC_PA,(uint32_t)p->descriptor);
    wr(b,G48_DESC_PA+4,(uint32_t)(p->descriptor>>32));
    wr(b,G48_CFG,1);
    a->armed=1;
    return 0;
}

static int finish(const struct arm *a,unsigned prefix)
{
    struct g44_board *b=a->b;
    if(!a->armed) return -1;
    const uint32_t pos=b->position+prefix;
    int issued=0;
    for(uint32_t i=0;i<b->poll_limit;i++){
        const uint32_t s=rd(b,G48_STATUS);
        if((s&(G48_PENDING|G48_DRAINED))==G48_DRAINED){
            /* Some implementations automatically retire failed requests
             * after draining. Do not write SELECT into a retired request. */
            if(!prefix || (issued && !(s&G48_PFX_FAULT) && rd(b,G48_VISIBLE_POS)==pos))
                return 0;
            break;
        }
        if(!issued && (s&(G48_PENDING|G48_DRAINED))==(G48_PENDING|G48_DRAINED)){
            wr(b,G48_SELECT_COOKIE,a->p->cookie);
            wr(b,G48_SELECT,G48_COMMIT|(prefix?prefix:G48_DISCARD));
            issued=1;
        }
        if(b->io.pause) b->io.pause(b->io.opaque);
    }
    b->poisoned=1;
    return -1;
}

int g48_verify(struct g48_pfx *p,struct g44_board *b,struct g3_program *plan,
               const uint32_t in[2],struct g44_mail *m,unsigned *kept)
{
    if(!kept) return -1;
    *kept=0;
    if(!p || !b || !plan || !in || !m || plan->m!=2 || plan->flags&2u ||
       in[0]>=G3_VOCAB || in[1]>=G3_VOCAB || b->max_ctx<2 ||
       b->position>b->max_ctx-2) return -1;
    struct arm arm={p,b,0};
    g48_map_target(p,b);
    if(g44_case_ex(b,plan,in,2,1,0,arm_verify,&arm,m) ||
       rd(b,G48_RESP_COOKIE)!=p->cookie || rd(b,G48_STATUS)!=(G48_PENDING|G48_DRAINED|3) ||
       m->slot[0].token>=G3_VOCAB || m->slot[1].token>=G3_VOCAB){
        if(arm.armed) (void)finish(&arm,0);
        return -1;
    }
    const unsigned k=m->slot[0].token==in[1]?2u:1u;
    if(finish(&arm,k)) return -1;
    p->active=(p->active+(3u-k))%3u;
    b->position+=k;
    b->bank^=1u;
    b->next=m->slot[k-1].token;
    g48_map_target(p,b);
    *kept=k;
    return 0;
}

enum g48_path g48_path(uint32_t caps,uint32_t actual,uint32_t expected,
                       unsigned m,int requested,int transport_ready)
{
    if(!requested || m!=2 || (caps&G48_CAPS)!=G48_CAPS) return G48_LEGACY;
    if(!transport_ready || !g48_enabled(caps,actual,expected,m))
        return G48_BUILD_MISMATCH;
    return G48_OFFICIAL;
}

int g48_layout(struct g48_layout *result,uint64_t pool,uint64_t capacity,uint64_t used,
               uint32_t context,uint64_t weights,uint64_t meta,uint64_t aux)
{
    const uint64_t ceiling=UINT64_C(1)<<49;
    const uint64_t snapshot=UINT64_C(20201472);
    if(!result || (pool|capacity)&4095u || pool>=ceiling || !capacity ||
       capacity>ceiling-pool || used>capacity || !weights || !meta || !aux ||
       (context!=128 && context!=512 && context!=1024 && context!=2048))
        return -1;
    const uint64_t kv=(UINT64_C(1088)*context+4095)&~UINT64_C(4095);
    const uint64_t sizes[G48_REGIONS]={snapshot,4096,weights,meta,aux,kv,kv};
    struct g48_layout plan={0};
    for(unsigned i=0;i<G48_REGIONS;i++){
        used=(used+4095)&~UINT64_C(4095);
        if(used>capacity || sizes[i]>capacity-used) return -1;
        plan.region[i]=(struct g44_span){pool+used,sizes[i]};
        used+=sizes[i];
    }
    plan.high_water=used;
    *result=plan;
    return 0;
}

int g48_round(struct g48_pfx *p,struct g44_board *b,struct g3_program *plan,
              const struct g48_draft_io *draft,uint32_t token,uint32_t output[2],
              unsigned *delivered,struct g44_mail *mail)
{
    uint32_t in[2]={token,0};
    if(!delivered) return -1;
    *delivered=0;
    if(!p || !b || !plan || !draft || !draft->trial || !draft->discard || !draft->commit ||
       !output || !mail || b->poisoned || token>=G3_VOCAB || b->position+2>b->max_ctx)
        return -1;
    if(draft->trial(draft->opaque,token,&in[1])){
        draft->discard(draft->opaque);
        return -1;
    }
    unsigned kept;
    if(g48_verify(p,b,plan,in,mail,&kept)){
        draft->discard(draft->opaque);
        return -1;
    }
    if(draft->commit(draft->opaque,in,kept,mail)){
        /* Target publication has happened. Require a fresh session if the
         * companion cache cannot be made canonical. */
        b->poisoned=1;
        return -1;
    }
    for(unsigned i=0;i<kept;i++) output[i]=mail->slot[i].token;
    *delivered=kept;
    return 0;
}
