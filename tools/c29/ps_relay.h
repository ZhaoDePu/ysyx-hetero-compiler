#ifndef C29_PS_RELAY_H
#define C29_PS_RELAY_H
#include <stdint.h>

enum { C29_VOCAB=248320, C29_WINDOWS=4, C29_CANDIDATE_BYTES=256 };
typedef struct { uint32_t epoch, dn_page, conv_page, kv_tail, draft_tail; } c29_visible;
typedef struct {
    c29_visible before;
    uint32_t epoch,count;
    uint64_t pending;
    uint8_t irq, failed, closed;
} c29_relay;

int c29_top1(const uint8_t rows[C29_CANDIDATE_BYTES],uint32_t *token,uint32_t *score);
int c29_begin(c29_relay *tx,const c29_visible *vis,uint32_t epoch,unsigned steps,unsigned stores);
int c29_retire(c29_relay *tx,uint32_t epoch,unsigned ticket,int ok);
int c29_irq(c29_relay *tx,uint32_t epoch,int ok);
int c29_publish(c29_relay *tx,unsigned accepted,unsigned draft_advance,c29_visible *out);
#endif
