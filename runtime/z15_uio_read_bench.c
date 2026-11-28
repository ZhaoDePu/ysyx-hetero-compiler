#define _POSIX_C_SOURCE 200809L
#include "ysyx_rt.h"

#include <errno.h>
#include <inttypes.h>
#include <stdlib.h>
#include <time.h>

static double now(void)
{
    struct timespec time;
    if (clock_gettime(CLOCK_MONOTONIC, &time))
        return -1;
    return (double)time.tv_sec + time.tv_nsec / 1e9;
}

static int bench(uint8_t *buffer, size_t size, int scalar, uint64_t *checksum)
{
    const char *error = NULL;
    ysyx_hal_t hal;
    if (setenv("YSYX_UIO_SCALAR_IO", scalar ? "1" : "0", 1) ||
        ysyx_hal_linux_open(&hal, NULL, NULL, &error)) {
        fprintf(stderr, "%s\n", error ? error : "cannot set DDR mode");
        return -1;
    }
    const double begin = now();
    int rc = begin < 0 || hal.cache_sync(hal.ctx, 0, size, YSYX_SYNC_FOR_HOST) ||
             hal.ddr_read(hal.ctx, 0, buffer, size);
    const double elapsed = now() - begin;
    hal.close(hal.ctx);
    if (rc || elapsed <= 0)
        return -1;
    uint64_t digest = 0;
    for (size_t i = 0; i < size; ++i)
        digest = digest * 31u + buffer[i];
    *checksum = digest;
    printf("mode=%s bytes=%zu seconds=%.6f MB/s=%.3f checksum=%016" PRIx64 "\n",
           scalar ? "scalar32" : "aligned64", size, elapsed, size / elapsed / 1e6, digest);
    return 0;
}

int main(int argc, char **argv)
{
    char *end = NULL;
    errno = 0;
    const unsigned long bytes = argc == 2 ? strtoul(argv[1], &end, 10) : 8u * 1024 * 1024;
    if (argc > 2 || (end && (end == argv[1] || *end)) || errno || !bytes || bytes > 32 * 1024 * 1024) {
        fprintf(stderr, "Usage: %s [bytes: 1..33554432]\n", argv[0]);
        return 2;
    }
    uint8_t *buffer = malloc(bytes);
    uint64_t scalar, wide;
    int rc = !buffer || bench(buffer, bytes, 1, &scalar) ||
             bench(buffer, bytes, 0, &wide) || scalar != wide;
    free(buffer);
    return rc;
}
