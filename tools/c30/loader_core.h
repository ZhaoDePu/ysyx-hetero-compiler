#ifndef C30_LOADER_CORE_H
#define C30_LOADER_CORE_H
#include <stdint.h>

#define C30_MAGIC UINT32_C(0x5a313547)
#define C30_ABI UINT32_C(0x00020001)
#define C30_GEOM UINT32_C(0x02020810)
#define C30_DDR_BASE UINT64_C(0x800000000)
#define C30_DDR_SIZE UINT64_C(0x60000000)

enum c30_profile { C30_AUTO, C30_P2B, C30_P2C, C30_GEN22 };

struct c30_metrics {
    double milliseconds;
    double tokens_per_second;
    double read_gbps;
    double write_gbps;
};

/* Capability negotiation for plans that declare their own required mask. */
enum c30_profile c30_select_plan(uint32_t magic,uint32_t abi,uint32_t caps,uint32_t required_caps);

int c30_identify(uint32_t magic,uint32_t abi,uint32_t caps,uint32_t geom,
                 enum c30_profile required,enum c30_profile *found);
int c30_window_limit(uint64_t base,uint64_t bytes,uint64_t *inclusive_limit);
int c30_clock_hz(const char *clock,uint32_t *hz);
int c30_measure(uint32_t hz,uint64_t cycles,uint64_t tokens,uint64_t read_bytes,
                uint64_t write_bytes,struct c30_metrics *out);
/* Epoch rollover is not permitted. 0=pending, 1=done, negative=failure. */
int c30_completion(uint32_t expected,uint32_t epoch,uint32_t status);
/* Four VC TOPK lines in DDR are separate from the NPC-local scalar mailbox. */
int c30_next_token(uint32_t expected,uint32_t epoch,uint32_t status,
                   const uint8_t frame[256],uint32_t *token,uint32_t *score);
#endif
