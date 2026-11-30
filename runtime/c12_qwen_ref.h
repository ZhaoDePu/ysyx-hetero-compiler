#ifndef YSYX_C12_QWEN_REF_H
#define YSYX_C12_QWEN_REF_H

#include "c11_qwen_ref.h"
#include <stddef.h>

typedef struct {
    int32_t hidden[QWEN_HIDDEN];
    uint8_t cache[2 * QWEN_KV_HEADS * (QWEN_HEAD_DIM + 4)];
    size_t cache_bytes;
} c12_qwen_capture;

typedef struct {
    const uint8_t *packed;
    int32_t *partials;
    unsigned rows, bits;
} valence_raw_projection;

typedef struct {
    const uint8_t *packed, *fine;
    const uint16_t *coefficients;
    int32_t *partials;
    unsigned channels;
} valence_block16_projection;

enum { C16_HEAD_PANEL = 16384, C16_PREFILL_ROWS = 16, C16_GROUPED_COLS = 496 };

typedef struct {
    const uint8_t *weights, *fine, *scale, *bias, *eq, *perm;
    const int8_t *a8;
    const int32_t *as;
    unsigned k, n, bits;
} c21_projection;

int c21_qwen_compatible(const qwen_reference *);

enum { C22_Q, C22_K, C22_V, C22_O, C22_GATE, C22_UP, C22_DOWN, C22_PROJECTIONS };
typedef struct {
    c21_projection projections[C22_PROJECTIONS];
    const uint8_t *norm_in, *norm_ffn;
} c22_layer;
typedef struct {
    c22_layer layer[QWEN_LAYERS];
    c21_projection head;
    const uint8_t *norm_final, *rope_base;
} c22_graph;

typedef struct {
    int (*epilogue)(void *, const c21_projection *, int32_t *);
    int (*epilogue_pair)(void *, const c21_projection *, int32_t *, int32_t *);
    void *ctx;
    unsigned head_panel;
    int (*project)(void *, const uint8_t *, unsigned, unsigned, unsigned, unsigned,
                   const int8_t *, int32_t *);
    int (*rope)(void *, int32_t *, int32_t *, const uint8_t *);
    int (*residual)(void *, int32_t *, const int32_t *);
    int (*project_block16)(void *, const uint8_t *, const uint8_t *, unsigned, unsigned, unsigned,
                           const int8_t *, const uint16_t *, int32_t *);
    int (*project_parallel)(void *, const valence_raw_projection *, unsigned, unsigned,
                            const int8_t *);
    int (*project_head)(void *, const uint8_t *, unsigned, unsigned, unsigned, unsigned,
                        unsigned, const int8_t *, int32_t *);
    int (*project_rows)(void *, const uint8_t *, unsigned, unsigned, unsigned, unsigned,
                        unsigned, const int8_t *, int32_t *);
    int (*project_block16_rows)(void *, const uint8_t *, const uint8_t *, unsigned, unsigned, unsigned,
                                const int8_t *, int32_t *);
    int (*project_block16_wide)(void *, const valence_block16_projection *, unsigned,
                                unsigned, unsigned, const int8_t *);
    int (*project_block16_reduce)(void *, const valence_block16_projection *, unsigned,
                                  unsigned, const int8_t *);
    int (*project_block16_pair)(void *, const valence_block16_projection *, unsigned, const int8_t *);
    int (*g11b_norm)(void *, const int32_t *, const uint8_t *, int32_t *, int8_t *, int32_t *);
    int (*g11b_softmax)(void *, const uint8_t *, int32_t *, unsigned, uint64_t *);
    int (*g11b_top)(void *, const int32_t *, unsigned[2]);
    int (*p22_fused)(void *, const c22_graph *, unsigned, const int32_t *,
                     unsigned *, unsigned, c12_qwen_capture *);
    int (*p22_head)(void *, const c21_projection *, unsigned[2]);
    int (*p22_q8)(void *, unsigned, const int32_t *, const void *, int8_t *, int32_t *);
    int (*p22_attention)(void *, unsigned, unsigned, const int32_t *, const int32_t *,
                         const int32_t *, const uint8_t *, int8_t *, int32_t *, uint8_t *);
} c12_qwen_device;

typedef struct {
    uint64_t raw_ns, block16_ns, norm_quant_ns, attention_ns, swiglu_ns;
} c18c_qwen_profile;

c18c_qwen_profile c12_qwen_cpu_profile(const qwen_reference *);

const int32_t *c16_qwen_prefill(qwen_reference *, const uint32_t *, unsigned);
/* Software-only P21A draft. Host bytes exclude explicitly requested diagnostics. */
typedef struct {
    uint64_t partial_bytes, host_bytes, diagnostic_bytes;
} c21_qwen_io;

int c21_qwen_enable(qwen_reference *, int export_logits);
c21_qwen_io c21_qwen_transfers(const qwen_reference *);

int c20_qwen_select(const qwen_reference *, int suppress_stop, unsigned *id);
int c14_qwen_block16(const qwen_reference *);
int c12_qwen_mixed(const qwen_reference *);
int c12_qwen_cache_bits(qwen_reference *, unsigned);
/* Bit 0..23 selects hardware layers, bit 24 selects the tied LM head. */
int c12_qwen_set_device(qwen_reference *, const c12_qwen_device *, uint32_t layers);
int c12_qwen_capture_layer(qwen_reference *, unsigned, c12_qwen_capture *);
int c16_qwen_capture_prefill(qwen_reference *, unsigned layer, c12_qwen_capture *, unsigned count);

#ifdef YSYX_C11B_NATIVE
/* Only token-only clients opt in. Diagnostic logit consumers retain full logits. */
void c12_z15_p22_chat(c11b_z15 *, int token_only);
int c12_z15_attach(qwen_reference *, c11b_z15 *, uint32_t layers);
/* Only after a trusted deployment profile has identified the Turbo image. */
int c16_z15_detect(const ysyx_hal_t *, valence_target *, int *turbo);
int c12_z15_enable_turbo(c11b_z15 *);
#endif
#endif
