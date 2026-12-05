#ifndef GEN3_CHAT_SESSION_H
#define GEN3_CHAT_SESSION_H

#include "bpe.h"
#include <stdio.h>

struct chat_stats {
    uint64_t wall, dma_bytes;
    uint32_t counters[6][4], error;
};

struct chat_backend {
    void *ctx;
    int (*step)(void *, uint32_t, uint32_t *);
    int (*reset)(void *);
    int (*begin)(void *, const uint8_t *, size_t, unsigned);
    void (*measure)(void *, struct chat_stats *);
    uint64_t pool_bytes;
    unsigned limit;
};

int chat_session(const struct chat_bpe *, struct chat_backend *, FILE *, FILE *,
                 unsigned max_new, int think, const char *mode);
#endif
