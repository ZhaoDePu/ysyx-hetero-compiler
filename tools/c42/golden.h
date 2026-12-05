#ifndef VALENCE_C42_GOLDEN_H
#define VALENCE_C42_GOLDEN_H
#include <stdint.h>

/* M rows, consecutive K, and M consecutive N outputs. */
int gen3_tc_w4(const uint8_t *w,const uint8_t *meta,unsigned n,unsigned k,
               unsigned m,const float *x,int32_t *out,uint64_t audit[3]);
int gen3_quant64(const uint32_t input[64],int8_t a8[64],uint16_t *scale);
uint32_t gen3_residual(uint32_t a,uint32_t b);
uint32_t gen3_sumsq(const uint32_t *input,unsigned count);
unsigned gen3_topk(const uint32_t *scores,unsigned n,unsigned keep,uint32_t *ids);
/* Candidate results exist only in o. Before epoch/B acknowledgement, out
 * remains untouched; afterwards it receives exactly the confirmed row. */
int gen3_dne_row(const uint32_t old[128],const uint32_t *key,const uint32_t *query,
                 const uint32_t *value,const uint32_t *alpha,const uint32_t *beta,
                 unsigned m,unsigned prefix,int state_zero,int commit,
                 uint32_t out[128],uint32_t *o);
#endif
