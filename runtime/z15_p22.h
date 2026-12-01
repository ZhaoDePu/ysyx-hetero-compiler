#ifndef YSYX_Z15_P22_H
#define YSYX_Z15_P22_H

#include "z15_cmdq.h"

enum { Z15_P22_VOCAB = 151936, Z15_P22_TOP_TILE = 256, Z15_P22_KV_TILE = 480,
       Z15_P22_KV_RECORD = 272, Z15_P22_CONTEXT = 2048 };
typedef enum { Z15_P22_RMS, Z15_P22_SWIGLU } z15_p22_q8_op;
typedef struct {
    uint32_t next, words, mask_stop;
} z15_p22_rank;
typedef struct {
    uint32_t dot, weight_scale, result, act_scale, bias;
    uint32_t channels, groups, dot_stride, weight_stride;
    uint32_t has_bias;
} z15_p22_shard;

int z15_p22_rank_init(z15_p22_rank *rank, unsigned words, unsigned mask_stop);
int z15_p22_top1(z15_cmdq_plan *plan, unsigned caps, z15_p22_rank *rank,
               unsigned first, const z15_p22_shard *shard);
/* *_begin leaves the op in flight. Fence NPU_DONE before reusing its SRAM. */
int z15_p22_top1_begin(z15_cmdq_plan *plan, unsigned caps, z15_p22_rank *rank,
                 unsigned first, const z15_p22_shard *t);
int z15_p22_q8(z15_cmdq_plan *plan, unsigned caps, z15_p22_q8_op op, unsigned n,
              uint32_t x, uint32_t y, uint32_t a8, uint32_t scale);
int z15_p22_q8_begin(z15_cmdq_plan *plan, unsigned caps, z15_p22_q8_op op, unsigned n,
               uint32_t x, uint32_t y, uint32_t a8, uint32_t scale);

/* To be wired only after Phase 22B capability negotiation. P22B supplies a
 * validated backend with its own discovered ABI before either hook exists. */
typedef struct {
    uint32_t q, k, v, result, rope, kv_ddr;
    uint32_t pos, valid;
    unsigned layer, query_head;
} z15_p22_gqa_job;
typedef struct {
    uint32_t ddr, sram, bytes, tag;
    unsigned port;
    int store;
} z15_p22_tma_job;
typedef struct {
    void *ctx;
    int (*gqa)(void *ctx, const z15_p22_gqa_job *job);
    int (*tma)(void *ctx, const z15_p22_tma_job *job);
} z15_p22_extensions;
/* Split a contiguous region across logical lanes mapped to physical HP0/1/3.
 * The callback records transfers. Callers join all returned tags before use.
 * A callback failure invalidates the whole not-yet-submitted plan. */
int z15_p22_route_weights(const z15_p22_extensions *ops, const z15_p22_tma_job *span,
                          const uint16_t weight[3]);
typedef struct {
    uint32_t ddr, sram, bytes, rows, ddr_stride, sram_stride, tag;
    int store;
} z15_p22_rect;

/* Rectangles indexed by logical lane 0/1/2 (HP0/HP1/HP3). */
int z15_p22_tri(z15_cmdq_plan *, unsigned caps, unsigned mask, const z15_p22_rect rect[3]);
int z15_p22_rope_kv(z15_cmdq_plan *, unsigned caps, unsigned input, unsigned coefficients,
                    unsigned rotated, unsigned record);
int z15_p22_g64(z15_cmdq_plan *, unsigned caps, unsigned n, unsigned x, unsigned a8, unsigned scale);
int z15_p22_g64_begin(z15_cmdq_plan *p, unsigned caps, unsigned n, unsigned x,
                unsigned a8, unsigned scale);

typedef struct {
    unsigned valid, first, values;
} z15_p22_attention;
int z15_p22_gqa_begin(z15_cmdq_plan *, unsigned caps, z15_p22_attention *, unsigned q,
                      unsigned valid, unsigned head);
int z15_p22_gqa_tile(z15_cmdq_plan *, unsigned caps, z15_p22_attention *,
                     unsigned kv, unsigned result, unsigned first, unsigned n, unsigned values);
#endif
