#ifndef GEN3_CHAT_BPE_H
#define GEN3_CHAT_BPE_H

#include <stddef.h>
#include <stdint.h>

#define CHAT_VOCAB 248320u
#define CHAT_EOS 248044u
#define CHAT_IM_START 248045u
#define CHAT_IM_END 248046u

struct chat_bpe {
    const uint8_t *map, *base, *added, *offsets, *merges, *data;
    size_t mapped;
    uint32_t added_count, merge_count;
};

int chat_bpe_open(struct chat_bpe *, const char *);
void chat_bpe_close(struct chat_bpe *);
const uint8_t *chat_bpe_token(const struct chat_bpe *, uint32_t, size_t *);
int chat_bpe_special(const struct chat_bpe *, uint32_t);
/* 0 success, 1 insufficient output room, -1 invalid input or allocation failure. */
int chat_bpe_encode(const struct chat_bpe *, const uint8_t *, size_t, int,
                    uint32_t *, size_t, size_t *);
int chat_utf8_valid(const uint8_t *, size_t);

struct chat_utf8 {
    uint8_t pending[4];
    size_t used;
};

typedef int (*chat_emit)(void *, const uint8_t *, size_t);
int chat_utf8_feed(struct chat_utf8 *, const uint8_t *, size_t, chat_emit, void *);
int chat_utf8_finish(struct chat_utf8 *, chat_emit, void *);

#endif
