/* The publish gate must preserve the active state and wait for valid B. */
#include "../../runtime/gen3_v32/board.h"

#include <assert.h>
#include <stdio.h>

struct regs {
    uint32_t data[128];
    unsigned selected,writes;
    int drop;
};

static uint32_t read_word(void *ctx,unsigned reg)
{
    return ((struct regs *)ctx)->data[reg/4];
}

static void write_word(void *ctx,unsigned reg,uint32_t value)
{
    struct regs *r=ctx;
    r->writes++;
    if(reg==G44_BANK){
        r->selected++;
        if(!r->drop) r->data[reg/4]=value;
    }
}

int main(void)
{
    struct regs r={0};
    r.data[G44_BANK/4]=10;
    r.data[G44_MBX/4]=0x12200;
    struct g44_board b={.io={&r,read_word,write_word,NULL,NULL},
                        .caps=G3_CAP_GQA_KV_ONLY,.epoch=34};
    const struct g44_mail mail={.header=0x12200};
    const uint32_t complete=G44_IDLE|G44_DONE|G44_ALL_B|0x12200u;
    r.data[G44_STATUS/4]=complete&~G44_ALL_B;
    assert(g50_publish_kv(&b,&mail) && !r.selected);
    b.poisoned=0;
    r.data[G44_STATUS/4]=complete-0x100;
    assert(g50_publish_kv(&b,&mail) && !r.selected);
    r.data[G44_STATUS/4]=complete|G44_FAULT;
    assert(g50_publish_kv(&b,&mail) && !r.selected);
    r.data[G44_STATUS/4]=complete;
    assert(!g50_publish_kv(&b,&mail));
    assert(r.selected==1 && r.data[G44_BANK/4]==6 && (r.data[G44_BANK/4]&3)==2);
    r.data[G44_BANK/4]=10;
    r.drop=1;
    assert(g50_publish_kv(&b,&mail) && b.poisoned);
    puts("PASS KV-only stale epoch/late B/SLVERR refusal and ambiguous BANK_SEL readback");
    return 0;
}
