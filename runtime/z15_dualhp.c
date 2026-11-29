#define _POSIX_C_SOURCE 200809L
#include "z15_dualhp.h"
#include "z15_cmdq.h"
#include "z15_regs.h"

#include <inttypes.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    ysyx_hal_t raw;
    int watch_hp, reset_needed, fault_reported, signal_reported;
    struct sigaction previous_int, previous_term;
} dualhp;

static volatile sig_atomic_t interrupted;
static dualhp *active;

static void request_stop(int signum)
{
    interrupted = signum;
}

static int read_raw(const dualhp *d, uint32_t reg, uint32_t *value)
{
    return d->raw.mmio_read32(d->raw.ctx, reg, value);
}

static int hp1_fault(dualhp *d, uint32_t ctrl, uint32_t errors)
{
    if (!(ctrl & Z15_DUAL_HP_FAULT) && !errors)
        return 0;
    if (!d->fault_reported) {
        fprintf(stderr, "Z15_DUAL_HP_ERROR ctrl=0x%08" PRIx32 " HP1_ERRORS=%" PRIu32 "\n",
                ctrl, errors);
        d->fault_reported = 1;
    }
    return -1;
}

static int check_fault(dualhp *d)
{
    uint32_t ctrl, errors;
    if (read_raw(d, Z15_DUAL_HP_CTRL, &ctrl))
        return -1;
    if (!(ctrl & Z15_DUAL_HP_FAULT))
        return 0;
    if (read_raw(d, Z15_HP1_ERRORS, &errors))
        return -1;
    return hp1_fault(d, ctrl, errors);
}

int z15_dualhp_interrupted(void)
{
    return interrupted != 0;
}

static int controlled_read(void *opaque, uint32_t reg, uint32_t *value)
{
    dualhp *d = opaque;
    if (z15_dualhp_interrupted() || read_raw(d, reg, value))
        return -1;
    if (d->watch_hp && (reg == Z15_ERROR || (reg == CMDQ_STATUS && !(*value & CMDQ_BUSY)) ||
        (reg == Z15_TMA_STATUS && !(*value & Z15_TMA_BUSY))))
        return check_fault(d);
    return 0;
}

static int controlled_write(void *opaque, uint32_t reg, uint32_t value)
{
    dualhp *d = opaque;
    if (z15_dualhp_interrupted() || d->fault_reported || (reg >= Z15_DUAL_HP_CTRL && reg <= Z15_HP1_ERRORS))
        return -1;
    return d->raw.mmio_write32(d->raw.ctx, reg, value);
}

static int controlled_write_ddr(void *opaque, uint32_t addr, const void *data, size_t size)
{
    dualhp *d = opaque;
    return z15_dualhp_interrupted() || d->fault_reported ? -1 : d->raw.ddr_write(d->raw.ctx, addr, data, size);
}

static int controlled_read_ddr(void *opaque, uint32_t addr, void *data, size_t size)
{
    dualhp *d = opaque;
    return z15_dualhp_interrupted() || d->fault_reported ? -1 : d->raw.ddr_read(d->raw.ctx, addr, data, size);
}

static int controlled_sync(void *opaque, uint32_t addr, size_t size, int for_device)
{
    dualhp *d = opaque;
    return z15_dualhp_interrupted() || d->fault_reported ? -1 : d->raw.cache_sync(d->raw.ctx, addr, size, for_device);
}

static void controlled_observe(void *opaque, ysyx_observation_t *stats)
{
    dualhp *d = opaque;
    d->raw.observe(d->raw.ctx, stats);
}

static int drain(const dualhp *d, uint32_t *ctrl)
{
    struct timespec start, now;
    if (clock_gettime(CLOCK_MONOTONIC, &start))
        return -1;
    for (unsigned attempt = 0;; ++attempt) {
        uint32_t engines, cmdq, tma, slots;
        if (read_raw(d, Z15_STATUS, &engines) || read_raw(d, CMDQ_STATUS, &cmdq) ||
            read_raw(d, Z15_TMA_STATUS, &tma) || read_raw(d, Z15_GPU_SLOTS, &slots) ||
            (d->watch_hp && read_raw(d, Z15_DUAL_HP_CTRL, ctrl)))
            return -1;
        if (!(engines & (Z15_NPU_BUSY | Z15_GPU_BUSY | Z15_DMA_BUSY)) &&
            !(cmdq & CMDQ_BUSY) && !(tma & Z15_TMA_BUSY) &&
            !(slots & Z15_GPU_PENDING) && !(*ctrl & Z15_DUAL_HP_BUSY))
            return 0;
        if ((d->raw.observe && attempt >= 1000000u) ||
            (!d->raw.observe && (clock_gettime(CLOCK_MONOTONIC, &now) || now.tv_sec - start.tv_sec > 10))) {
            fputs("Z15_DUAL_HP_BUSY: engines did not drain before mode change\n", stderr);
            return -1;
        }
        /* MMIO polling advances simulated time. Only the Linux device needs backoff. */
        if (!d->raw.observe) {
            const struct timespec pause = {0, 50000};
            nanosleep(&pause, NULL);
        }
    }
}

static int change_mode(dualhp *d, uint32_t mode)
{
    uint32_t ctrl, errors;
    if (mode != 0 && mode != 1 && mode != 3)
        return -1;
    if (drain(d, &ctrl) || read_raw(d, Z15_HP1_ERRORS, &errors))
        return -1;
    d->reset_needed |= (ctrl & 3u) != 0;
    const int fault = hp1_fault(d, ctrl, errors);
    if (mode && (fault || z15_dualhp_interrupted()))
        return -1;
    if (mode && (ctrl & 3u)) {
        if (d->raw.mmio_write32(d->raw.ctx, Z15_DUAL_HP_CTRL, 0) || drain(d, &ctrl))
            return -1;
        if ((ctrl & 3u) || check_fault(d) || z15_dualhp_interrupted())
            return -1;
    }
    if (mode)
        d->reset_needed = 1;
    if (d->raw.mmio_write32(d->raw.ctx, Z15_DUAL_HP_CTRL, mode) ||
        read_raw(d, Z15_DUAL_HP_CTRL, &ctrl) || (ctrl & 3u) != mode)
        return -1;
    d->reset_needed = mode != 0;
    return fault || hp1_fault(d, ctrl, errors) ? -1 : 0;
}

static int finish(dualhp *d)
{
    uint32_t ctrl = 0;
    const int rc = d->reset_needed ? change_mode(d, 0) : !d->watch_hp ? drain(d, &ctrl) : 0;
    if (d->reset_needed)
        fputs("Z15_DUAL_HP_CLEANUP_ERROR: could not verify hardware mode 0\n", stderr);
    if (interrupted && !d->signal_reported) {
        fprintf(stderr, "Z15_DUAL_HP_INTERRUPTED signal=%d\n", (int)interrupted);
        d->signal_reported = 1;
    }
    return rc || d->fault_reported || interrupted ? -1 : 0;
}

static void controlled_close(void *opaque)
{
    dualhp *d = opaque;
    finish(d);
    sigaction(SIGINT, &d->previous_int, NULL);
    sigaction(SIGTERM, &d->previous_term, NULL);
    active = NULL;
    interrupted = 0;
    if (d->raw.close)
        d->raw.close(d->raw.ctx);
    free(d);
}

static int supported(const ysyx_hal_t *hal)
{
    const unsigned required = Z15_CAP_DUAL_HP1 | Z15_CAP_P19A | Z15_CAP_CMDQ;
    uint32_t magic, version, ext, flags, status;
    return !hal->mmio_read32(hal->ctx, Z15_MAGIC, &magic) && magic == Z15_MAGIC_VALUE &&
           !hal->mmio_read32(hal->ctx, Z15_VERSION, &version) &&
           (version & Z15_VERSION_COMPAT_MASK) == Z15_VERSION_VALUE &&
           !hal->mmio_read32(hal->ctx, Z15_STATUS, &status) && (status & Z15_LOCKED) &&
           !hal->mmio_read32(hal->ctx, Z15_EXT_VERSION, &ext) && ext == Z15_P18_VERSION &&
           !hal->mmio_read32(hal->ctx, Z15_CAP_FLAGS, &flags) && (flags & required) == required;
}

static int attach(ysyx_hal_t *hal, unsigned mode, int optional, int watch_hp, const char **error)
{
    const char *why = "Z15_DUAL_HP_UNSUPPORTED: a ready Phase 20A shell with dual HP1 is required";
    if (watch_hp && !supported(hal)) {
        if (optional)
            return 0;
        goto failed;
    }
    why = "Z15_DUAL_HP_SETUP: could not acquire process signal ownership";
    if (active)
        goto failed;
    dualhp *d = calloc(1, sizeof(*d));
    if (!d)
        goto failed;
    d->raw = *hal;
    d->watch_hp = watch_hp;
    struct sigaction action = {0};
    action.sa_handler = request_stop;
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGINT, &action, &d->previous_int)) {
        free(d);
        goto failed;
    }
    if (sigaction(SIGTERM, &action, &d->previous_term)) {
        sigaction(SIGINT, &d->previous_int, NULL);
        free(d);
        goto failed;
    }
    active = d;
    why = "Z15_DUAL_HP_SETUP: mode change or HP1 health check failed";
    if (watch_hp && change_mode(d, mode)) {
        finish(d);
        sigaction(SIGINT, &d->previous_int, NULL);
        sigaction(SIGTERM, &d->previous_term, NULL);
        active = NULL;
        interrupted = 0;
        free(d);
        goto failed;
    }
    *hal = (ysyx_hal_t){
        d, controlled_read, controlled_write,
        d->raw.ddr_write ? controlled_write_ddr : NULL,
        d->raw.ddr_read ? controlled_read_ddr : NULL,
        d->raw.cache_sync ? controlled_sync : NULL,
        d->raw.observe ? controlled_observe : NULL, controlled_close
    };
    return 0;

failed:
    if (error)
        *error = why;
    return -1;
}

int z15_dualhp_attach(ysyx_hal_t *hal, int controlled, const char **error)
{
    return z15_dualhp_attach_policy(hal, controlled, 1, error);
}

int z15_dualhp_attach_policy(ysyx_hal_t *hal, int controlled, int eligible, const char **error)
{
    const char *mode = getenv("YSYX_DUAL_HP");
    if (!mode || !strcmp(mode, "off"))
        return 0;
    if (!strcmp(mode, "auto")) {
        const char *exec = getenv("YSYX_EXEC_MODE");
        if (!eligible || (exec && !strcmp(exec, "mmio")))
            return 0;
        const char *ready = getenv("YSYX_DUAL_HP_READY");
        if (!controlled && (!ready || strcmp(ready, "1")))
            return 0;
        return attach(hal, 1, 1, 1, error);
    }
    if (!strcmp(mode, "on") || !strcmp(mode, "stripe4k"))
        return attach(hal, !strcmp(mode, "on") ? 1u : 3u, 0, 1, error);
    if (error)
        *error = "YSYX_DUAL_HP requires off, auto, on or stripe4k";
    return -1;
}

int z15_dualhp_bench_attach(ysyx_hal_t *hal, const char **error)
{
    return hal->mmio_read32 == controlled_read ? -1 : attach(hal, 0, 0, 1, error);
}

int z15_dualhp_set(ysyx_hal_t *hal, uint32_t mode)
{
    if (hal->mmio_read32 != controlled_read)
        return -1;
    dualhp *d = hal->ctx;
    return d->watch_hp ? change_mode(d, mode) : -1;
}

int z15_dualhp_stats(const ysyx_hal_t *hal, z15_hp1_stats *stats)
{
    *stats = (z15_hp1_stats){0};
    if (hal->mmio_read32 != controlled_read)
        return 0;
    dualhp *d = hal->ctx;
    uint32_t ctrl;
    if (!d->watch_hp)
        return 0;
    if (z15_dualhp_interrupted() || read_raw(d, Z15_DUAL_HP_CTRL, &ctrl) ||
        read_raw(d, Z15_HP1_READ_BEATS, &stats->reads) ||
        read_raw(d, Z15_HP1_WRITE_BEATS, &stats->writes) ||
        read_raw(d, Z15_HP1_ERRORS, &stats->errors))
        return -1;
    stats->mode = ctrl & 3u;
    return hp1_fault(d, ctrl, stats->errors);
}

void z15_dualhp_report(FILE *out, const char *phase, const z15_hp1_stats *before,
                       const z15_hp1_stats *after)
{
    const uint32_t reads = after->reads - before->reads;
    const uint32_t writes = after->writes - before->writes;
    fprintf(out, "C19_HP1 %s mode=%" PRIu32 " read_beats=%" PRIu32
                 " write_beats=%" PRIu32 " errors=%" PRIu32 " bytes=%" PRIu64 "\n",
            phase, after->mode, reads, writes, after->errors, ((uint64_t)reads + writes) * 32u);
}

int z15_dualhp_finish(ysyx_hal_t *hal)
{
    return hal->mmio_read32 == controlled_read ? finish(hal->ctx) : 0;
}

const ysyx_hal_t *z15_dualhp_raw(const ysyx_hal_t *hal)
{
    return hal->mmio_read32 == controlled_read ? &((dualhp *)hal->ctx)->raw : hal;
}


int z15_session_guard(ysyx_hal_t *guard, const ysyx_hal_t *hal)
{
    if (hal->mmio_read32 == controlled_read)
        return 0;
    *guard = *hal;
    guard->close = NULL;
    const char *error = NULL;
    if (attach(guard, 0, 0, 0, &error)) {
        if (error)
            fprintf(stderr, "%s\n", error);
        return -1;
    }
    return 1;
}

int z15_session_drain(const ysyx_hal_t *hal)
{
    uint32_t ctrl = 0;
    const dualhp local = {.raw = *hal};
    return drain(hal->mmio_read32 == controlled_read ? hal->ctx : &local, &ctrl);
}
