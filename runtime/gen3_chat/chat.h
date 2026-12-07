#ifndef GEN3_CHAT_SESSION_H
#define GEN3_CHAT_SESSION_H

#include "bpe.h"
#include <stdio.h>

#define CHAT_MAX_CONTEXT 2048u
#define CHAT_MAX_NEW 1024u

struct chat_stats {
    uint64_t wall, dma_bytes;
    uint64_t counters[6][4];
    uint32_t error;
};

struct chat_backend {
    void *ctx;
    int (*step)(void *, uint32_t, uint32_t *);
    int (*reset)(void *);
    int (*begin)(void *, const uint8_t *, size_t, unsigned);
    void (*measure)(void *, struct chat_stats *);
    uint64_t pool_bytes;
    unsigned limit;
    unsigned mtp,prefill_chunk;
    int tune_mtp;
    int (*batch)(void *,uint32_t,const uint32_t *,unsigned,uint32_t[4],unsigned *,unsigned *);
    int (*prefill)(void *,const uint32_t *,unsigned,uint32_t *);
    int official;
    const int *last_spec;
    int (*report)(void *,double);
};

static inline int chat_context_supported(unsigned ctx)
{
    return ctx==128u || ctx==512u || ctx==1024u || ctx==2048u;
}

int chat_session(const struct chat_bpe *, struct chat_backend *, FILE *, FILE *,
                 unsigned max_new, int think, const char *mode);
#endif
