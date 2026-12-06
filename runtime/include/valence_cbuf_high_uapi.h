#ifndef VALENCE_CBUF_HIGH_UAPI_H
#define VALENCE_CBUF_HIGH_UAPI_H
#include "valence_cbuf_uapi.h"
#define VALENCE_CBUF_HIGH_PATH "/dev/valence_cbuf_high"
#define VALENCE_CBUF_HIGH_ABI 2u
#define VALENCE_CBUF_CPU_ONLY 1u
#define VALENCE_CBUF_WINDOWED 2u
#define VALENCE_CBUF_GEN3_DMA 4u
struct valence_cbuf_high_caps {
    __u32 abi_version;
    __u32 features;
    __u64 max_mmap_bytes;
    __u64 reserved;
};
#define VALENCE_CBUF_IOC_HIGH_CAPS _IOR(VALENCE_CBUF_IOC_MAGIC, 4, struct valence_cbuf_high_caps)
#endif
