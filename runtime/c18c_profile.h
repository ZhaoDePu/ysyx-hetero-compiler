#ifndef YSYX_C18C_PROFILE_H
#define YSYX_C18C_PROFILE_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline int c18c_profile_enabled(void)
{
    const char *requested = getenv("YSYX_QWEN_PROFILE");
    return requested && !strcmp(requested, "1");
}

static inline uint64_t c18c_stamp(int enabled)
{
    struct timespec ts;
    if (!enabled || clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts))
        return 0;
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static inline void c18c_add(uint64_t *counter, uint64_t start)
{
    if (start) {
        const uint64_t end = c18c_stamp(1);
        if (end >= start)
            *counter += end - start;
    }
}

#endif
