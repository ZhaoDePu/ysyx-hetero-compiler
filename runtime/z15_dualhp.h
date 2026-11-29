#ifndef YSYX_Z15_DUALHP_H
#define YSYX_Z15_DUALHP_H

#include "ysyx_rt.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    Z15_DUAL_HP_CTRL = 0x1b0, Z15_HP1_READ_BEATS = 0x1b4,
    Z15_HP1_WRITE_BEATS = 0x1b8, Z15_HP1_ERRORS = 0x1bc,
    Z15_DUAL_HP_BUSY = 0x100, Z15_DUAL_HP_FAULT = 0x200,
    Z15_DUAL_HP_MIN_BYTES = 8192,
};

typedef struct {
    uint32_t mode, reads, writes, errors;
} z15_hp1_stats;

/* The caller still owns hal if attach fails. Controlled is true for simulation. */
int z15_dualhp_attach(ysyx_hal_t *hal, int controlled, const char **error);
int z15_dualhp_attach_policy(ysyx_hal_t *, int controlled, int eligible, const char **);
int z15_linux_open_policy(ysyx_hal_t *, const char *, const char *, int eligible, const char **);
int z15_verilator_open_policy(ysyx_hal_t *, int eligible, const char **);
/* The paired benchmark must verify capability even for its mode-0 baseline. */
int z15_dualhp_bench_attach(ysyx_hal_t *hal, const char **error);
int z15_dualhp_set(ysyx_hal_t *hal, uint32_t mode);
int z15_dualhp_stats(const ysyx_hal_t *hal, z15_hp1_stats *stats);
void z15_dualhp_report(FILE *out, const char *phase, const z15_hp1_stats *before,
                       const z15_hp1_stats *after);
int z15_dualhp_finish(ysyx_hal_t *hal);
int z15_dualhp_interrupted(void);
int z15_session_guard(ysyx_hal_t *guard, const ysyx_hal_t *hal);
int z15_session_drain(const ysyx_hal_t *hal);
const ysyx_hal_t *z15_dualhp_raw(const ysyx_hal_t *hal);

#ifdef __cplusplus
}
#endif

#endif
