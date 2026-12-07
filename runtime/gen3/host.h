#ifndef VALENCE_GEN3_HOST_H
#define VALENCE_GEN3_HOST_H

#include <stddef.h>
#include <stdint.h>

#define G3_ABI UINT32_C(0x00030001)
#define G3_MAGIC UINT32_C(0x5a313547)
#define G3_CAP_GQA_KV_ONLY (UINT32_C(1)<<15)
#define G3_VOCAB UINT32_C(248320)
#define G3_MAX_IMAGE 16384u

struct g3_program {
    uint8_t *bytes;
    size_t size;
    uint32_t commands, m, flags;
};

struct g3_reply {
    uint16_t epoch;
    uint8_t prefix, writes_drained, fault;
    uint32_t token[4];
};

struct g3_transport {
    void *context;
    int (*start)(void *,const void *,size_t,const uint32_t *,unsigned,
                 unsigned,uint16_t *);
    int (*finish)(void *,struct g3_reply *);
    int (*cancel_drain)(void *);
};

struct g3_session {
    uint32_t caps, context_tokens, next_token;
    unsigned visible_bank;
    uint16_t last_epoch;
    int have_epoch, poisoned;
};

/* Start receives shadow bank, physical valid slots via the program, and slot
 * inputs. A failed start may still have reached hardware, hence cancel_drain
 * is mandatory. Finish must deliver the mailbox only after the final AXI B. */
int g3_open(struct g3_session *,uint32_t magic,uint32_t abi,uint32_t caps,uint32_t token);
int g3_parse(struct g3_program *,uint8_t *,size_t,uint32_t caps);
int g3_patch(struct g3_program *,uint32_t context,unsigned prefix,int cold);
int g3_decode(struct g3_session *,struct g3_program *,const struct g3_transport *,
              const uint32_t *draft,unsigned count,uint32_t out[4],unsigned *delivered);
#endif
