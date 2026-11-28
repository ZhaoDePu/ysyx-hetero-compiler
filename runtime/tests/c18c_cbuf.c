#include "../hal_linux_uio.c"

#include <assert.h>
#include <stdarg.h>
#include <stddef.h>

typedef char info_layout[(sizeof(struct valence_cbuf_info) == 24 &&
    offsetof(struct valence_cbuf_info, phys_base) == 8 &&
    offsetof(struct valence_cbuf_info, pool_size) == 16) ? 1 : -1];
typedef char sync_layout[(sizeof(struct valence_cbuf_sync) == 24 &&
    offsetof(struct valence_cbuf_sync, length) == 8 &&
    offsetof(struct valence_cbuf_sync, flags) == 16 &&
    offsetof(struct valence_cbuf_sync, reserved) == 20) ? 1 : -1];
typedef char frozen_ioc[(VALENCE_CBUF_IOC_GET_INFO == 0x80185601u &&
    VALENCE_CBUF_IOC_SYNC_FOR_DEVICE == 0x40185602u &&
    VALENCE_CBUF_IOC_SYNC_FOR_CPU == 0x40185603u) ? 1 : -1];

enum { TEST_FD = 33, CONTROL_FD = 34, UIO_FD = 35 };
static uint8_t control_map[64], pool_map[128];
static unsigned opens[3], closes[3], mappings, unmaps, scans;
static int map_error;
static struct valence_cbuf_info metadata = {1, 64, Z15_POOL_BASE, Z15_POOL_SIZE};
static unsigned long last;
static unsigned calls;
static int open_error, sync_error, interrupted;

int __wrap_open(const char *path, int flags, ...)
{
    if (!strcmp(path, "/dev/uio0") || !strcmp(path, "/dev/uio1")) {
        assert(flags == (O_RDWR | O_SYNC | O_CLOEXEC));
        const int fd = path[8] == '0' ? CONTROL_FD : UIO_FD;
        ++opens[fd - TEST_FD];
        return fd;
    }
    assert(!strcmp(path, VALENCE_CBUF_DEV_PATH));
    assert(flags == (O_RDWR | O_CLOEXEC));
    ++opens[0];
    if (open_error) {
        errno = open_error;
        return -1;
    }
    return TEST_FD;
}

int __wrap_ioctl(int fd, unsigned long request, ...)
{
    assert(fd == TEST_FD);
    ++calls;
    last = request;
    va_list args;
    va_start(args, request);
    void *arg = va_arg(args, void *);
    va_end(args);
    if (interrupted) {
        interrupted = 0;
        errno = EINTR;
        return -1;
    }
    if (request == VALENCE_CBUF_IOC_GET_INFO) {
        *(struct valence_cbuf_info *)arg = metadata;
        return 0;
    }
    const struct valence_cbuf_sync *s = arg;
    assert(s->offset == 3 && s->length == 61 && !s->flags && !s->reserved);
    if (!sync_error)
        return 0;
    errno = EIO;
    return -1;
}

FILE *__wrap_fopen(const char *path, const char *mode)
{
    static char content[42];
    const char *attribute = strstr(path, "maps/map0/");
    const int control = strstr(path, "/uio0/") != NULL;
    if (attribute && !strcmp(attribute + 10, "addr"))
        snprintf(content, sizeof(content), "%#x", control ? Z15_REG_BASE : Z15_POOL_BASE);
    else if (attribute && !strcmp(attribute + 10, "size"))
        snprintf(content, sizeof(content), "%#x", control ? Z15_REGISTER_SIZE : Z15_POOL_SIZE);
    else if (attribute && !strcmp(attribute + 10, "offset"))
        strcpy(content, "0");
    else if (strstr(path, "/uio1/name"))
        strcpy(content, "z15-dma");
    else
        return NULL;
    return fmemopen(content, strlen(content), mode);
}

DIR *__wrap_opendir(const char *path)
{
    assert(!strcmp(path, "/sys/class/uio"));
    scans = 0;
    static int directory;
    return (DIR *)(void *)&directory;
}

struct dirent *__wrap_readdir(DIR *dir)
{
    static struct dirent entry;
    (void)dir;
    if (scans++)
        return NULL;
    strcpy(entry.d_name, "uio1");
    return &entry;
}

int __wrap_closedir(DIR *dir)
{
    (void)dir;
    return 0;
}

int __wrap_flock(int fd, int flags)
{
    assert(fd == CONTROL_FD && flags == (LOCK_EX | LOCK_NB));
    return 0;
}

void *__wrap_mmap(void *addr, size_t bytes, int prot, int flags, int fd, off_t offset)
{
    assert(!addr && !offset && prot == (PROT_READ | PROT_WRITE) && flags == MAP_SHARED);
    assert(bytes == (fd == CONTROL_FD ? Z15_REGISTER_SIZE : Z15_POOL_SIZE));
    if (fd == TEST_FD && map_error) {
        errno = ENOMEM;
        return MAP_FAILED;
    }
    ++mappings;
    return fd == CONTROL_FD ? control_map : pool_map;
}

int __wrap_munmap(void *addr, size_t bytes)
{
    assert(addr == (bytes == Z15_REGISTER_SIZE ? control_map : pool_map));
    ++unmaps;
    return 0;
}

int __wrap_close(int fd)
{
    assert(fd >= TEST_FD && fd <= UIO_FD);
    ++closes[fd - TEST_FD];
    return 0;
}

static void integration(void)
{
    const char *error = NULL;
    ysyx_hal_t hal = {0};
    const unsigned original_cbuf_opens = opens[0];
    assert(!setenv("YSYX_DDR_BACKEND", "auto", 1));
    assert(!ysyx_hal_linux_open(&hal, "/dev/uio0", NULL, &error));
    assert(((linux_hal_t *)hal.ctx)->cached_cbuf && opens[0] == original_cbuf_opens + 1);
    assert(opens[1] == 1 && !opens[2]);
    hal.close(hal.ctx);
    assert(closes[0] == 1 && closes[1] == 1 && mappings == 2 && unmaps == 2);
    map_error = 1;
    assert(ysyx_hal_linux_open(&hal, "/dev/uio0", NULL, &error));
    assert(!opens[2] && closes[0] == 2 && closes[1] == 2 && mappings == 3 && unmaps == 3);
    map_error = 0;
    open_error = ENOENT;
    assert(!ysyx_hal_linux_open(&hal, "/dev/uio0", NULL, &error));
    assert(!((linux_hal_t *)hal.ctx)->cached_cbuf && opens[2] == 1);
    hal.close(hal.ctx);
    assert(closes[2] == 1 && mappings == unmaps);
    assert(!setenv("YSYX_DDR_BACKEND", "cbuf", 1));
    assert(ysyx_hal_linux_open(&hal, "/dev/uio0", NULL, &error) && opens[2] == 1);
    open_error = EBUSY;
    assert(!setenv("YSYX_DDR_BACKEND", "auto", 1));
    assert(ysyx_hal_linux_open(&hal, "/dev/uio0", NULL, &error) && opens[2] == 1);
    const unsigned probes = opens[0];
    assert(!setenv("YSYX_DDR_BACKEND", "uio", 1));
    assert(!ysyx_hal_linux_open(&hal, "/dev/uio0", "/dev/uio1", &error));
    assert(opens[0] == probes && opens[2] == 2);
    hal.close(hal.ctx);
    assert(closes[2] == 2 && mappings == unmaps);
}

int main(void)
{
    unsigned char pool[128] = {0}, out[61], in[61];
    memset(in, 0xa6, sizeof(in));
    linux_hal_t hal = {.dma_fd = -1, .ddr = pool};
    const char *reason = NULL;
    open_error = ENOENT;
    assert(open_cbuf(&hal, &reason) == 1 && !hal.cached_cbuf && !calls);
    open_error = EBUSY;
    assert(open_cbuf(&hal, &reason) == -1 && !hal.cached_cbuf && !calls);
    open_error = EACCES;
    assert(open_cbuf(&hal, &reason) == -1 && !hal.cached_cbuf);
    open_error = 0;
    metadata.abi_version = 2;
    assert(open_cbuf(&hal, &reason) == -1 && !hal.cached_cbuf);
    metadata.abi_version = 1;
    metadata.pool_size -= 4096;
    assert(open_cbuf(&hal, &reason) == -1 && !hal.cached_cbuf);
    metadata.pool_size = Z15_POOL_SIZE;
    metadata.phys_base += 4096;
    assert(open_cbuf(&hal, &reason) == -1 && !hal.cached_cbuf);
    metadata.phys_base = Z15_POOL_BASE;
    metadata.cacheline_bytes = 32;
    assert(open_cbuf(&hal, &reason) == -1 && !hal.cached_cbuf);
    metadata.cacheline_bytes = 64;
    interrupted = 1;
    assert(!open_cbuf(&hal, &reason) && hal.cached_cbuf);
    assert(!ddr_write(&hal, 3, in, sizeof(in)));
    assert(!cache_sync(&hal, 3, sizeof(in), YSYX_SYNC_FOR_DEVICE));
    assert(last == VALENCE_CBUF_IOC_SYNC_FOR_DEVICE);
    assert(!cache_sync(&hal, 3, sizeof(out), YSYX_SYNC_FOR_HOST));
    assert(last == VALENCE_CBUF_IOC_SYNC_FOR_CPU);
    assert(!ddr_read(&hal, 3, out, sizeof(out)) && !memcmp(out, in, sizeof(in)));
    assert(!pool[2] && !pool[64]);
    const unsigned before = calls;
    assert(cache_sync(&hal, Z15_POOL_SIZE - 1, 2, YSYX_SYNC_FOR_HOST));
    assert(cache_sync(&hal, 3, sizeof(out), 7));
    assert(!cache_sync(&hal, Z15_POOL_SIZE, 0, YSYX_SYNC_FOR_HOST));
    assert(before == calls);
    sync_error = 1;
    assert(cache_sync(&hal, 3, sizeof(out), YSYX_SYNC_FOR_HOST) == -1);
    sync_error = 0;
    integration();
    puts("C18C cbuf UAPI, exclusive selection, bounded copies and directional sync PASS");
    return 0;
}
