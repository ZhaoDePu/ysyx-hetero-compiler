#ifndef VALENCE_CBUF_UAPI_H
#define VALENCE_CBUF_UAPI_H

#include <linux/ioctl.h>
#include <linux/types.h>

#define VALENCE_CBUF_DEV_PATH   "/dev/valence_cbuf"
#define VALENCE_CBUF_IOC_MAGIC  'V'
#define VALENCE_CBUF_ABI_VER    1u

struct valence_cbuf_info {
    __u32 abi_version;      /* = 1 */
    __u32 cacheline_bytes;  /* 64 on Cortex-A53 */
    __u64 phys_base;        /* 0x40000000 */
    __u64 pool_size;        /* 0x20000000 (512 MiB) */
};

struct valence_cbuf_sync {
    __u64 offset;           /* [0, pool_size) */
    __u64 length;           /* offset + length <= pool_size */
    __u32 flags;            /* must be 0 */
    __u32 reserved;         /* must be 0 */
};

#define VALENCE_CBUF_IOC_GET_INFO        _IOR(VALENCE_CBUF_IOC_MAGIC, 0x01, struct valence_cbuf_info)
#define VALENCE_CBUF_IOC_SYNC_FOR_DEVICE _IOW(VALENCE_CBUF_IOC_MAGIC, 0x02, struct valence_cbuf_sync)
#define VALENCE_CBUF_IOC_SYNC_FOR_CPU    _IOW(VALENCE_CBUF_IOC_MAGIC, 0x03, struct valence_cbuf_sync)

#endif
