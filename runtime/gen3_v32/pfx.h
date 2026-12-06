#ifndef VALENCE_P5_PFX_H
#define VALENCE_P5_PFX_H

#include "board.h"

enum {
    G48_CFG=0x260,G48_REQ_COOKIE=0x264,G48_DESC_PA=0x268,G48_STATUS=0x270,
    G48_RESP_COOKIE=0x274,G48_SELECT_COOKIE=0x278,G48_SELECT=0x27c,G48_VISIBLE_POS=0x280,
    G48_PENDING=1u<<8,G48_DRAINED=1u<<9,G48_PFX_FAULT=1u<<10,
    G48_CAPS=(1u<<12)|(1u<<14)|(1u<<7)
};
#define G48_COMMIT (UINT32_C(1)<<31)
#define G48_DISCARD (UINT32_C(1)<<30)

struct g48_pfx {
    struct g44_span banks[3];
    uint64_t descriptor;
    int (*store)(void *,const uint8_t[64]);
    void *opaque;
    uint32_t cookie;
    unsigned active;
};

int g48_enabled(uint32_t caps,uint32_t actual,uint32_t expected,unsigned m);
int g48_open(struct g48_pfx *,struct g44_board *,const struct g44_span[3],
             uint64_t,int (*)(void *,const uint8_t[64]),void *);
void g48_map_target(const struct g48_pfx *,struct g44_board *);
void g48_legacy_published(struct g48_pfx *);
int g48_verify(struct g48_pfx *,struct g44_board *,struct g3_program *,const uint32_t[2],
               struct g44_mail *,unsigned *);

enum g48_region { G48_SNAPSHOT, G48_PFX_PAGE, G48_W4, G48_META, G48_AUX,
                  G48_KV0, G48_KV1, G48_REGIONS };
struct g48_layout {
    struct g44_span region[G48_REGIONS];
    uint64_t high_water;
};
int g48_layout(struct g48_layout *,uint64_t,uint64_t,uint64_t,
               uint32_t,uint64_t,uint64_t,uint64_t);

enum g48_path { G48_LEGACY, G48_BUILD_MISMATCH, G48_OFFICIAL };
enum g48_path g48_path(uint32_t,uint32_t,uint32_t,unsigned,int,int);

/* A trial draft writes only shadow. commit is called after the target prefix is
 * published and must advance canonical draft KV using the target's TAP state. */
struct g48_draft_io {
    void *opaque;
    int (*trial)(void *,uint32_t,uint32_t *);
    void (*discard)(void *);
    int (*commit)(void *,const uint32_t[2],unsigned,const struct g44_mail *);
};
int g48_round(struct g48_pfx *,struct g44_board *,struct g3_program *,
              const struct g48_draft_io *,uint32_t,uint32_t[2],unsigned *,
              struct g44_mail *);

#endif
