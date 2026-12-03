#include "ps_relay.h"
#include <string.h>

static uint32_t u32le(const uint8_t *p)
{
    return (uint32_t)p[0]|(uint32_t)p[1]<<8|(uint32_t)p[2]<<16|(uint32_t)p[3]<<24;
}

/* The VC TOPK readback places the FP32 score at bits 31:0 and
 * the uint16 local ID at bits 47:32. Positions in the 4-line frame
 * supply window identity. Epoch and completion come from P2B MMIO. */
int c29_top1(const uint8_t rows[C29_CANDIDATE_BYTES],uint32_t *token,uint32_t *score)
{
    uint32_t best=0,best_id=0;
    int present=0;
    for (unsigned i=0;i<C29_WINDOWS;i++) {
        const uint8_t *p=rows+i*64u;
        uint32_t bits=u32le(p);
        uint32_t local=(uint32_t)p[4]|(uint32_t)p[5]<<8;
        uint32_t id=(i<<16)|local;
        float v,old;
        if ((bits&UINT32_C(0x7fffffff))>UINT32_C(0x7f800000) ||
            (bits==UINT32_C(0xff800000) && local==65535u)) continue;
        if (id>=C29_VOCAB) return -1;
        memcpy(&v,&bits,sizeof(v));
        memcpy(&old,&best,sizeof(old));
        if (!present || v>old || (v==old && id<best_id)) {
            best=bits;best_id=id;present=1;
        }
    }
    if (!present) return -2;
    *token=best_id;
    *score=best;
    return 0;
}

int c29_begin(c29_relay *tx,const c29_visible *vis,uint32_t epoch,unsigned steps,unsigned stores)
{
    if (epoch<=vis->epoch || !steps || steps>2 || !stores || stores>64 ||
        vis->dn_page>1 || vis->conv_page>1 || UINT32_MAX-vis->kv_tail<steps) return -1;
    memset(tx,0,sizeof(*tx));
    tx->before=*vis;
    tx->epoch=epoch;
    tx->count=steps;
    tx->pending=stores==64 ? UINT64_MAX : ((UINT64_C(1)<<stores)-1);
    return 0;
}

int c29_retire(c29_relay *tx,uint32_t epoch,unsigned ticket,int ok)
{
    uint64_t reserved;
    if (tx->closed || epoch!=tx->epoch || !ticket || ticket>64) return -1;
    reserved=UINT64_C(1)<<(ticket-1);
    if (!(tx->pending&reserved)) return -2;
    tx->pending&=~reserved;
    if (!ok) tx->failed=1;
    return 0;
}

int c29_irq(c29_relay *tx,uint32_t epoch,int ok)
{
    if (tx->closed || tx->irq || epoch!=tx->epoch) return -1;
    tx->irq=1;
    if (!ok) tx->failed=1;
    return 0;
}

int c29_publish(c29_relay *tx,unsigned accepted,unsigned draft_advance,c29_visible *out)
{
    c29_visible next;
    if (tx->closed || tx->failed || !tx->irq || tx->pending) return -1;
    if (accepted!=tx->count || draft_advance>accepted || UINT32_MAX-tx->before.draft_tail<draft_advance) return -2;
    next=tx->before;
    next.epoch=tx->epoch;
    next.dn_page^=1;
    next.conv_page^=1;
    next.kv_tail+=accepted;
    next.draft_tail+=draft_advance;
    tx->closed=1;
    *out=next;
    return 0;
}
