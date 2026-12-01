#ifndef P22_VC_H
#define P22_VC_H

#include <stddef.h>
#include <stdint.h>

enum {
    P22_HIDDEN = 896, P22_INTER = 4864, P22_GROUP = 64, P22_HEADS = 14,
    P22_KV_HEADS = 2, P22_VOCAB = 151936, P22_STOP0 = 151643, P22_STOP1 = 151645,
    P22_LUT_WORDS = 4097, P22_CACHE_HEAD = 68, P22_CACHE_TOKEN = 272,
    P22_CONTEXT = 2048, P22_KV_TILE = 480, P22_MAX_TILE = 256
};

typedef struct {
    int32_t score[2];
    uint32_t id[2];
    uint32_t next;
} p22_top;

void p22_top_init(p22_top *state);
int p22_top_push(p22_top *state, unsigned first, const int32_t *q16, unsigned count);
int p22_top_finish(const p22_top *state, unsigned masked, uint32_t *id, uint8_t *debug16);
int32_t p22_quant(const int32_t *in, int8_t *out, unsigned width);
void p22_rms_width(const int32_t *x, const uint8_t *gamma_le, unsigned width, int32_t *out);
void p22_rms(const int32_t *x, const uint8_t *gamma_le, int32_t *out);
void p22_swiglu(int32_t *gate, const int32_t *up, unsigned width, const uint8_t *exp_le);
void p22_rotate_width(int32_t *x, unsigned heads, unsigned dim, const uint8_t *cos_sin_le);
void p22_rotate(int32_t *x, unsigned heads, const uint8_t *cos_sin_le);
void p22_pack_kv8_width(const int32_t *x, unsigned dim, uint8_t *record);
void p22_pack_kv8(const int32_t *x, uint8_t *record);
int p22_gqa_width(const int32_t *q, const uint8_t *cache, unsigned valid,
                  unsigned heads, unsigned dim, const uint8_t *exp_le, int32_t *out);
int p22_gqa(const int32_t *q, const uint8_t *cache, unsigned valid,
            const uint8_t *exp_le, int32_t *out);

#endif
