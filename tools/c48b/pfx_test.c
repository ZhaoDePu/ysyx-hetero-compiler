/* Execute the real MMIO prefix driver, including all late-write error paths. */
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "../../runtime/gen3_v32/pfx.h"

enum fault { GOOD, LATE, SLVERR, STALE, TIMEOUT, AUTO_RETIRE };
struct mock {
    uint32_t r[0x10000/4], inputs[2], ticks, starts, selected, discarded, cancel;
    unsigned fail, hit, pos, vote[2], draft_commits, draft_discards;
};
static uint32_t read32(void *c,unsigned a) { return ((struct mock *)c)->r[a/4]; }
static void write32(void *c,unsigned a,uint32_t v)
{
    struct mock *x=c;
    x->r[a/4]=v;
    if(a==G44_CTRL && v==G44_START){
        x->starts++;
        x->r[G44_STATUS/4]=G44_RUNNING;
        x->r[G48_STATUS/4]=G48_PENDING;
    }
    if(a==G44_CTRL && v==G44_CANCEL){
        x->cancel++;
        x->r[G44_STATUS/4]=G44_IDLE|G44_ALL_B;
        x->r[G48_STATUS/4]=G48_PENDING|G48_DRAINED;
    }
    if(a==G48_SELECT){
        assert(x->r[G48_STATUS/4]&G48_DRAINED);
        assert(x->r[G48_SELECT_COOKIE/4]==x->r[G48_REQ_COOKIE/4]);
        if(v&G48_DISCARD){
            x->discarded++;
            x->r[G48_STATUS/4]=G48_DRAINED;
        }else{
            unsigned p=v&15;
            assert((x->r[G44_STATUS/4]&G44_ALL_B) && x->r[G48_STATUS/4]==(G48_PENDING|G48_DRAINED|3));
            assert(p==(x->hit?2u:1u));
            x->selected=p;
            x->r[G48_VISIBLE_POS/4]=x->r[G44_SEQ/4]+p;
            x->r[G48_STATUS/4]=G48_DRAINED;
        }
    }
}
static void tick(void *c)
{
    struct mock *x=c;
    if(!x->starts || ++x->ticks<2 || x->fail==TIMEOUT || x->selected || x->discarded) return;
    const unsigned e=x->r[G44_EPOCH/4]&255;
    x->r[G44_MBX/4]=G44_MAIL_READY|(e<<8)|3;
    x->r[G44_SLOTS/4]=x->vote[0];
    x->r[G44_SLOTS/4+4]=x->vote[1];
    x->r[G44_STATUS/4]=G44_IDLE|G44_DONE|(e<<8)|((x->fail==LATE && x->ticks==2)?0:G44_ALL_B);
    if(x->fail==SLVERR) x->r[G44_ERROR/4]=6;
    x->r[G48_STATUS/4]=G48_PENDING|((x->r[G44_STATUS/4]&G44_ALL_B)?G48_DRAINED|3:0);
    x->r[G48_RESP_COOKIE/4]=x->r[G48_REQ_COOKIE/4]-(x->fail==STALE);
    if(x->fail==AUTO_RETIRE){
        x->r[G48_STATUS/4]=G48_DRAINED|G48_PFX_FAULT;
        x->r[G44_ERROR/4]=6;
    }
}
static int stage(void *c,const uint32_t *x,unsigned m,unsigned pos,unsigned bank)
{
    struct mock *r=c;
    assert(m==2 && pos==r->pos && bank==0);
    memcpy(r->inputs,x,m*sizeof(*x));
    return 0;
}
static int descriptor(void *c,const uint8_t w[64])
{
    const struct mock *x=c;
    assert(!memcmp(w,"PFX1",4) && w[4]==1 && w[8]==2 &&
           (w[48]|(unsigned)w[49]<<8)==x->pos && w[53]==8);
    assert(w[0x14]==0x09 && w[0x1c]==0x08); /* high PA words and shadow order */
    return 0;
}
static int draft_trial(void *c,uint32_t seed,uint32_t *guess)
{
    struct mock *x=c;
    assert(x->inputs[0]==seed);
    *guess=x->inputs[1];
    return 0;
}
static void draft_discard(void *c){ ((struct mock *)c)->draft_discards++; }
static int draft_commit(void *c,const uint32_t input[2],unsigned prefix,const struct g44_mail *mail)
{
    struct mock *x=c;
    assert(x->selected==prefix && x->inputs[1]==input[1] && x->vote[prefix-1]==mail->slot[prefix-1].token);
    x->draft_commits++;
    return 0;
}

static void run(unsigned fault,unsigned hit,unsigned pos,unsigned seed,unsigned guess,
                unsigned vote0,unsigned vote1)
{
    struct mock x={0};
    x.fail=fault;x.hit=hit;x.pos=pos;x.vote[0]=vote0;x.vote[1]=vote1;
    x.inputs[0]=seed;x.inputs[1]=guess;
    x.r[G44_CAPS/4]=0x5cbf;
    x.r[G44_STATUS/4]=G44_IDLE|G44_ALL_B;
    struct g44_board b={.io={&x,read32,write32,tick,stage},.caps=0x5cbf,.poll_limit=10,
                        .timeout_cycles=55,.max_ctx=2048,.position=pos};
    const struct g44_span banks[3]={{UINT64_C(0x820000000),20201472},
        {UINT64_C(0x850000000),20201472},{UINT64_C(0x900000000),20201472}};
    b.regions[G44_STATE0]=banks[0];b.regions[G44_STATE1]=banks[1];
    struct g48_pfx p;
    assert(!g48_open(&p,&b,banks,UINT64_C(0x852000000),descriptor,&x));
    uint8_t a[96]={0};
    struct g3_program plan={.bytes=a,.size=96,.m=2,.commands=1};
    a[64]=6;
    const struct g48_draft_io draft={&x,draft_trial,draft_discard,draft_commit};
    uint32_t output[2]={0};
    struct g44_mail m;
    unsigned got=0;
    int rc=g48_round(&p,&b,&plan,&draft,seed,output,&got,&m);
    if(fault==GOOD || fault==LATE){
        assert(!rc && got==(hit?2u:1u) && x.starts==1 && x.selected==got && !x.discarded);
        assert(b.position==pos+got && b.next==x.vote[got-1] && output[got-1]==b.next);
        assert(x.draft_commits==1 && !x.draft_discards);
        assert(p.active==(hit?1u:2u) && b.regions[G44_STATE1].addr==banks[p.active].addr);
    }else{
        assert(rc && !got && x.starts==1 && !x.selected && x.discarded==(fault!=AUTO_RETIRE) && b.position==pos);
        assert(!x.draft_commits && x.draft_discards==1);
        assert(p.active==0);
        if(fault==TIMEOUT) assert(x.cancel==1);
    }
}

int main(int argc,char **argv)
{
    assert(g48_enabled(0x5cbf,0x1234,0x1234,2));
    assert(!g48_enabled(0xcbf,0x1234,0x1234,2));
    assert(!g48_enabled(0xc3f,0x1234,0x1234,2));
    assert(!g48_enabled(0x5cbf,0x1234,0,2));
    assert(!g48_enabled(0x5cbf,0x1234,0x1235,2));
    assert(!g48_enabled(0x5cbf,0x1234,0x1234,4));
    struct g48_layout plan;
    assert(g48_path(0xcbf,0x1234,0x1234,2,1,1)==G48_LEGACY);
    assert(g48_path(0x5cbf,0x1234,0x1234,2,1,0)==G48_BUILD_MISMATCH);
    assert(g48_path(0x5cbf,0x1234,0x1234,2,1,1)==G48_OFFICIAL);
    assert(!g48_layout(&plan,0x40000000,536870912,485482496,2048,18153472,1935360,19328));
    assert(plan.high_water<536870912 && plan.region[G48_PFX_PAGE].addr%4096==0);
    assert(g48_layout(&plan,0x40000000,536870912,530000000,2048,18153472,1935360,19328));
    assert(g48_layout(&plan,(UINT64_C(1)<<49)-4096,536870912,485482496,2048,1,1,1));
    run(GOOD,0,7,31,99,101,102);run(GOOD,1,7,31,99,99,102);
    run(LATE,0,7,31,99,101,102);run(SLVERR,0,7,31,99,101,102);
    run(STALE,0,7,31,99,101,102);run(TIMEOUT,0,7,31,99,101,102);
    run(AUTO_RETIRE,0,7,31,99,101,102);
    if(argc==2){
        FILE *f=fopen(argv[1],"r");
        assert(f);
        unsigned pos,seed,guess,v0,v1,prefix,n=0,hit=0,reject=0;
        int fields;
        while((fields=fscanf(f,"%u%u%u%u%u%u",&pos,&seed,&guess,&v0,&v1,&prefix))==6){
            assert((prefix==2 && guess==v0) || (prefix==1 && guess!=v0));
            run(GOOD,prefix==2,pos,seed,guess,v0,v1);
            n++;hit+=prefix==2;reject+=prefix==1;
        }
        assert(fields==EOF && !ferror(f) && n>0);
        assert(!fclose(f));
        printf("Real-weight witness transactions: %u; p=2: %u; p=1: %u; target replays: 0\n",n,hit,reject);
    }
    puts("PASS PFX caps, p=1/p=2, late B, SLVERR, stale cookie, timeout/discard");
    return 0;
}
