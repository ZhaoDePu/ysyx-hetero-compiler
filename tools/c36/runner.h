#ifndef C36_RUNNER_H
#define C36_RUNNER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    C36_NPC_BYTES=16384, C36_VC_BYTES=2048, C36_STAGE_FIELDS=23,
    C36_INDEX=0, C36_CONST=1, C36_CONST_N=2, C36_OUT=3, C36_OUT_N=4,
    C36_HIDDEN=5, C36_CONV=6, C36_DN=9, C36_KV=12, C36_TOP=15, C36_QUEUES=16
};

struct c36_memory {
    uint8_t *ddr;
    uint64_t base, span;
    int device_words;
};

struct c36_stage {
    uint32_t meta[C36_STAGE_FIELDS];
    uint8_t npc[C36_NPC_BYTES], vc[C36_VC_BYTES];
    size_t npc_n, vc_n;
    const char *path;
};

typedef int (*c36_submit)(void *, const struct c36_memory *, const struct c36_stage *, uint64_t *);

int c36_window(uint64_t, uint64_t, uint64_t *);
int c36_check_iomem(const char *, uint64_t, uint64_t);
int c36_relocate(const uint8_t *, size_t, uint8_t *, size_t *, uint64_t, uint64_t,
                 uint32_t, uint32_t, uint32_t);
int c36_run(const char *, const char *, const struct c36_memory *, uint32_t, unsigned,
            c36_submit, void *);

int c36_probe_history(const char *, const char *, const struct c36_memory *, uint32_t,
                      c36_submit, void *);

#ifdef __cplusplus
}
#endif
#endif
