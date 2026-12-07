#ifndef VALENCE_GEN3_V32_BOARD_H
#define VALENCE_GEN3_V32_BOARD_H

#include "../gen3/host.h"

enum g44_register {
    G44_MAGIC=0, G44_VERSION=4, G44_CAPS=8, G44_BUILD=12,
    G44_CTRL=0x10, G44_STATUS=0x14, G44_ERROR=0x18, G44_EPOCH=0x1c,
    G44_SEQ=0x20, G44_CONTEXT=0x24, G44_BANK=0x28, G44_TIMEOUT=0x2c,
    G44_BASE=0x40, G44_MBX=0x100, G44_CYCLES=0x104, G44_SLOTS=0x110,
    G44_TOP_IDS=0x150, G44_TOP_SCORES=0x190, G44_COUNTERS=0x200,
    G44_TCM=0x4000, G44_CONTROL_BYTES=65536
};
enum { G44_IDLE=1, G44_RUNNING=2, G44_DONE=4, G44_FAULT=8,
       G44_CANCEL_DRAINED=16, G44_ALL_B=32 };
enum { G44_START=1, G44_CANCEL=2, G44_RESET=4, G44_SWAP=8 };
enum g44_region { G44_W4,G44_META,G44_AUX,G44_STATE0,G44_STATE1,G44_KV0,G44_KV1,G44_FP16,G44_REGIONS };
#define G44_ABI UINT32_C(0x00030002)
#define G44_CAP_MTP (UINT32_C(1)<<7)
#define G44_MAIL_READY UINT32_C(0x80000000)
#define G44_MAIL_TOP16 UINT32_C(0x01000000)

struct g44_slot { uint32_t token,score,fp16,flags; };
struct g44_mail {
    uint32_t header;
    uint64_t cycles;
    struct g44_slot slot[4];
    uint32_t top_ids[16],top_scores[16],counters[6][4];
};
struct g44_span { uint64_t addr,size; };
struct g44_io {
    void *opaque;
    uint32_t (*read)(void *,unsigned);
    void (*write)(void *,unsigned,uint32_t);
    void (*pause)(void *);
    int (*stage)(void *,const uint32_t *,unsigned,unsigned,unsigned);
};
enum g49_role { G49_TARGET,G49_DRAFT,G49_REPAIR,G49_ROLES };
struct g49_ledger {
    uint64_t counters[6][4],cycles[G49_ROLES],elapsed_ns[G49_ROLES],jobs;
};
uint32_t g49_timeout(uint32_t override,uint32_t history,unsigned slots);
void g49_account(struct g49_ledger *,const uint32_t *,const struct g44_mail *,enum g49_role);

struct g44_board {
    struct g44_io io;
    struct g44_span regions[G44_REGIONS];
    uint32_t caps,timeout_cycles,poll_limit,position,max_ctx,hidden_dim,kv_layers,next;
    uint16_t epoch;
    unsigned bank;
    int poisoned;
    struct g49_ledger *ledger;
    uint64_t (*clock_ns)(void);
    enum g49_role role;
};
int g44_open(struct g44_board *,const struct g44_io *,const struct g44_span[G44_REGIONS],
             uint32_t hidden,uint32_t max_ctx,uint32_t timeout,uint32_t polls,uint32_t token);
int g44_parse(struct g3_program *,uint8_t *,size_t,uint32_t);
int g44_load_tcm(struct g44_board *, const uint8_t *,size_t);
typedef int (*g44_arm_fn)(void *);
int g44_case_ex(struct g44_board *,struct g3_program *,const uint32_t *,unsigned,unsigned,
                unsigned,g44_arm_fn,void *,struct g44_mail *);
int g44_case(struct g44_board *,struct g3_program *,const uint32_t *,unsigned,unsigned,
             struct g44_mail *);
int g50_publish_kv(struct g44_board *,const struct g44_mail *);
int g44_companion(struct g44_board *,struct g3_program *,uint32_t,int,uint32_t,struct g44_mail *);
int g44_step(struct g44_board *,struct g3_program *,const uint32_t *,unsigned,
             uint32_t[4],unsigned *,struct g44_mail *);
int g44_prefill(struct g44_board *,struct g3_program *,const uint32_t *,uint32_t *,struct g44_mail *);
unsigned g44_prefill_slots(unsigned maximum,unsigned remaining);
int g44_prefill_option(const char *,unsigned *);
unsigned g44_prefill_limit(unsigned requested,uint32_t caps);
/* plans are indexed by actual active slot count (1..4). */
int g44_optimistic(struct g44_board *,struct g3_program *const plans[5],const uint32_t *,unsigned,
                   uint32_t[4],unsigned *,unsigned *,struct g44_mail *);
#endif
