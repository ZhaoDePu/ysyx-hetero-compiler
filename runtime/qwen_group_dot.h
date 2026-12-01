#ifndef QWEN_GROUP_DOT_H
#define QWEN_GROUP_DOT_H

#include <stdint.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

static inline int qwen_signed_nibble(uint8_t byte)
{
    return (int)((byte & 15u) ^ 8u) - 8;
}

static inline int qwen_group_dot(const uint8_t *w, const int8_t *a, unsigned group,
                     unsigned bits, int sum_a)
{
#if defined(__AVX2__)
    __m256i mask = _mm256_set1_epi8(15);
    __m256i offset = _mm256_set1_epi8(8);
    __m256i one = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    if (bits == 8) {
        for (unsigned i = 0; i < group; i += 16) {
            __m128i w8 = _mm_loadu_si128((const __m128i *)(const void *)(w + i));
            __m128i a8 = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_cvtepi8_epi16(w8),
                                                        _mm256_cvtepi8_epi16(a8)));
        }
    } else {
        for (unsigned i = 0; i < group / 2; i += 32) {
            __m256i packed = _mm256_loadu_si256((const __m256i *)(const void *)(w + i));
            __m256i lo = _mm256_xor_si256(_mm256_and_si256(packed, mask), offset);
            __m256i hi = _mm256_xor_si256(_mm256_and_si256(_mm256_srli_epi16(packed, 4), mask), offset);
            __m256i left = _mm256_unpacklo_epi8(lo, hi);
            __m256i right = _mm256_unpackhi_epi8(lo, hi);
            __m256i wl = _mm256_permute2x128_si256(left, right, 0x20);
            __m256i wr = _mm256_permute2x128_si256(left, right, 0x31);
            __m256i al = _mm256_loadu_si256((const __m256i *)(const void *)(a + 2 * i));
            __m256i ar = _mm256_loadu_si256((const __m256i *)(const void *)(a + 2 * i + 32));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(wl, al), one));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(wr, ar), one));
        }
    }
    int32_t lanes[8];
    _mm256_storeu_si256((__m256i *)(void *)lanes, acc);
    int dot = bits == 4 ? -8 * sum_a : 0;
    for (unsigned i = 0; i < 8; ++i)
        dot += lanes[i];
    return dot;
#else
    int dot = 0;
    (void)sum_a;
    if (bits == 8) {
        for (unsigned i = 0; i < group; ++i)
            dot += ((int)(w[i] ^ 128u) - 128) * a[i];
    } else {
        for (unsigned i = 0; i < group / 2; ++i)
            dot += qwen_signed_nibble(w[i]) * a[2 * i] + qwen_signed_nibble(w[i] >> 4) * a[2 * i + 1];
    }
    return dot;
#endif
}

#endif
