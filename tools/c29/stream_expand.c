#include "stream_expand.h"
#include <string.h>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
void c29_expand_lines(const uint8_t *dense,uint8_t *native,size_t lines)
{
    for (size_t i=0;i<lines;i++,dense+=32,native+=64) {
#if defined(__aarch64__) && defined(__ARM_NEON)
        const uint8x16_t zero=vdupq_n_u8(0);
        const uint8x16_t low=vld1q_u8(dense),high=vld1q_u8(dense+16);
        vst1q_u8(native,low);vst1q_u8(native+16,high);
        vst1q_u8(native+32,zero);vst1q_u8(native+48,zero);
#else
        memcpy(native,dense,32);
        memset(native+32,0,32);
#endif
    }
}
