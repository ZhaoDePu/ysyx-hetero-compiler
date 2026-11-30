/* Standalone G12F benchmark, with the C20 exact RMS arithmetic. */
#include "layout.h"
#include "valence_sc_g11.h"
#include "valence_sc_g12.h"
#define INLINE static inline __attribute__((always_inline))
#define PTR(type, offset) ((volatile type *)(offset))

INLINE unsigned lane_index(void)
{
    unsigned lane;
    __asm__ volatile("csrrs %0, 0xcc3, x0" : "=r"(lane));
    return lane;
}

INLINE void reconverge(void)
{
    __asm__ volatile("fence iorw, iorw" ::: "memory");
}

INLINE uint32_t umax(uint32_t a, uint32_t b)
{
    uint32_t temp;
    __asm__("sltu %0,%1,%2\nneg %0,%0\nxor %2,%2,%1\nand %0,%0,%2\nxor %0,%0,%1"
            : "=&r"(temp), "+&r"(a), "+&r"(b));
    return temp;
}

INLINE uint32_t umin(uint32_t a, uint32_t b)
{
    return UINT32_MAX - umax(UINT32_MAX - a, UINT32_MAX - b);
}

INLINE uint32_t magnitude(int32_t x)
{
    const uint32_t mask = 0u - ((uint32_t)x >> 31);
    return ((uint32_t)x ^ mask) - mask;
}

/* Return the low quotient word and require hi < divisor. */
INLINE uint32_t divide_tail(uint32_t hi, uint32_t lo, uint32_t divisor)
{
    if (!hi)
        return lo / divisor;
    uint32_t q = 0;
    for (unsigned n = 32; n; --n) {
        const unsigned shift = n - 1;
        const uint32_t next = hi * 2u + ((lo >> shift) & 1u);
        const unsigned take = (hi >> 31) || next >= divisor;
        hi = take ? next - divisor : next;
        q = (q << 1) | take;
    }
    return q;
}

INLINE uint64_t mean_square(uint64_t sum)
{
    /* 896 = 7 * 128. Shift first to keep the divide in two 32-bit words. */
    sum >>= 7;
    const uint32_t hi = (uint32_t)(sum >> 32);
    return ((uint64_t)(hi / 7u) << 32) | divide_tail(hi % 7u, (uint32_t)sum, 7u);
}

INLINE uint32_t sqrt_exact(uint64_t n)
{
    uint64_t x = n;
    uint32_t shift = 0;
    while (x >= (UINT32_C(1) << 28)) {
        x >>= 2;
        ++shift;
    }
    const uint32_t y = valence_rsqrt_broadcast_q16((uint32_t)x, 0);
    const uint32_t seed = (uint32_t)(((x * y) << shift) >> 24);
    if ((uint64_t)seed * seed <= n && (uint64_t)(seed + 1u) * (seed + 1u) > n)
        return seed;

    uint64_t remainder = n, root = 0;
    for (uint64_t bit = UINT64_C(1) << 52; bit; bit >>= 2) {
        const uint64_t threshold = root + bit;
        root >>= 1;
        if (remainder >= threshold) {
            remainder -= threshold;
            root += bit;
        }
    }
    return (uint32_t)root;
}

INLINE uint64_t reciprocal(uint32_t divisor)
{
    /* 2^60 reciprocal. Inputs to normalize are below 2^57, so the
       estimate can be low by at most one and a single correction is exact. */
    const uint32_t hi = UINT32_C(1) << 28;
    return ((uint64_t)(hi / divisor) << 32) |
        divide_tail(hi % divisor, 0, divisor);
}

INLINE uint64_t multiply_shift60(uint64_t x, uint64_t y)
{
    uint32_t xl = (uint32_t)x, xh = (uint32_t)(x >> 32);
    uint32_t yl = (uint32_t)y, yh = (uint32_t)(y >> 32);
    const uint64_t p0 = (uint64_t)xl * yl, p1 = (uint64_t)xl * yh;
    const uint64_t p2 = (uint64_t)xh * yl, p3 = (uint64_t)xh * yh;
    const uint64_t mid = (p0 >> 32) + (uint32_t)p1 + (uint32_t)p2;
    const uint64_t high = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
    return (high << 4) | ((uint32_t)mid >> 28);
}

INLINE int32_t normalize(int32_t x, int32_t gamma, uint32_t root, uint64_t inv)
{
    const uint64_t product = (uint64_t)magnitude(x) * magnitude(gamma) + root / 2;
    const uint32_t bound = UINT32_C(1) << 26;
    uint64_t q = multiply_shift60(product, inv);
    q += product - q * root >= root;
    q = umin((uint32_t)q | (0u - (uint32_t)((q >> 32) != 0)), bound);
    const uint32_t sign = 0u - (((uint32_t)x ^ (uint32_t)gamma) >> 31);
    return (int32_t)(((uint32_t)q ^ sign) - sign);
}

INLINE void stats(unsigned lane)
{
    volatile const int32_t *x = PTR(int32_t, C22_NL_IN);
    volatile uint32_t *scratch = PTR(uint32_t, C22_STATS);
    uint64_t sum = 0;
    for (unsigned i = lane; i < C22_HIDDEN; i += 8) {
        const int32_t v = x[i];
        sum += (int64_t)v * v;
    }
    scratch[4 + lane * 2] = (uint32_t)sum;
    scratch[5 + lane * 2] = (uint32_t)(sum >> 32);
}

INLINE void stats_merge(void)
{
    volatile uint32_t *scratch = PTR(uint32_t, C22_STATS);
    uint64_t total = 0;
    for (unsigned lane = 0; lane < 8; ++lane) {
        const uint64_t hi = scratch[5 + lane * 2];
        total += (hi << 32) | scratch[4 + lane * 2];
    }
    const uint32_t root = sqrt_exact(mean_square(total) + 4295u);
    const uint64_t inv = reciprocal(root);
    scratch[0] = root;
    scratch[1] = (uint32_t)inv;
    scratch[2] = (uint32_t)(inv >> 32);
}

INLINE int32_t clamp_q16(int64_t x)
{
    const int32_t limit = 1 << 26;
    return x > limit ? limit : x < -limit ? -limit : (int32_t)x;
}

INLINE int32_t round_shift(int64_t x, unsigned shift)
{
    const uint64_t mag = x < 0 ? (uint64_t)-x : (uint64_t)x;
    const int64_t result = (int64_t)((mag + (UINT64_C(1) << (shift - 1))) >> shift);
    return clamp_q16(x < 0 ? -result : result);
}

INLINE void emit_a8(const volatile int32_t *src, volatile uint32_t *out, unsigned scale)
{
    for (unsigned i = 0; i < 64; i += 4) {
        uint32_t packed = 0;
        for (unsigned j = 0; j < 4; ++j) {
            const int32_t v = src[i + j];
            const unsigned q = umin((magnitude(v) + scale / 2) / scale, 127);
            packed |= ((v < 0 ? -q : q) & 255u) << (8 * j);
        }
        out[i / 4] = packed;
    }
}

INLINE void norm_or_swiglu(unsigned group, unsigned stride, int norm)
{
    volatile const int32_t *x = PTR(int32_t, C22_NL_IN);
    volatile const int32_t *aux = PTR(int32_t, C22_NL_AUX);
    volatile int32_t *out = PTR(int32_t, C22_NL_Q16);
    volatile const uint32_t *s = PTR(uint32_t, C22_STATS);
    const uint32_t root = norm ? s[0] : 0;
    const uint64_t inv = norm ? ((uint64_t)s[2] << 32) | s[1] : 0;
    const unsigned groups = (norm ? C22_HIDDEN : C22_INTER) / 64;
    for (; group < groups; group += stride) {
        const unsigned base = group * 64u;
        uint32_t peak = 0;
        for (unsigned i = base; i < base + 64; ++i) {
            const int32_t input = x[i];
            const int32_t value = norm ? normalize(input, aux[i], root, inv) :
                round_shift((int64_t)valence_silu_q16(input) * aux[i], 16);
            out[i] = value;
            peak = umax(peak, magnitude(value));
        }
        const uint32_t scale = umax(1, (peak + 63u) / 127u);
        PTR(uint32_t, C22_SCALE)[group] = scale;
        emit_a8(out + base, PTR(uint32_t, C22_A8) + base / 4, scale);
    }
}

INLINE void rope(unsigned lane, unsigned first_head)
{
    volatile int32_t *qk = PTR(int32_t, C22_NL_IN);
    const volatile uint32_t *phase = PTR(uint32_t, C22_PHASE);
    const unsigned pos = PTR(uint32_t, C22_ARGS)[0];
    for (unsigned d = lane; d < 32; d += 8) {
        const uint32_t cs = valence_sincos(phase[d] * pos);
        const int c = (int16_t)(cs >> 16), s = (int16_t)cs;
        for (unsigned h = first_head; h < first_head + 2; ++h) {
            const unsigned a = h * 64 + d, b = a + 32;
            const int32_t x = qk[a], y = qk[b];
            qk[a] = round_shift((int64_t)c * x - (int64_t)s * y, 15);
            qk[b] = round_shift((int64_t)s * x + (int64_t)c * y, 15);
        }
    }
}

INLINE void append(unsigned lane)
{
    if (lane >= 4)
        return;
    const unsigned pos = PTR(uint32_t, C22_ARGS)[1] - 1;
    volatile uint32_t *dst = PTR(uint32_t, C22_KV + pos * C22_KV_BYTES) + 17 * lane;
    volatile const int32_t *src = lane < 2 ? PTR(int32_t, C22_NL_IN) + (14 + lane) * 64 :
        PTR(int32_t, C22_NL_AUX) + (lane - 2) * 64;
    uint32_t peak = 0;
    for (unsigned i = 0; i < 64; ++i)
        peak = umax(peak, magnitude(src[i]));
    const uint32_t scale = umax(1, (peak + 63u) / 127u);
    emit_a8(src, dst, scale);
    dst[16] = scale;
}

#ifdef C22_PORTABLE_COLLECTIVE
/* Software rendezvous makes the two physical cohorts exchange each
 * iteration's partials before either one advances to the next iteration.
 * Ready/ack have one writer per lane; a separate GPU job initializes them. */
INLINE void exchange(unsigned head, unsigned lane, unsigned epoch, int max,
                     uint32_t *a, uint32_t *b)
{
    volatile uint32_t *page = PTR(uint32_t, C22_ATTN_EXCHANGE) + head * 32;
    if (epoch > 1)
        for (unsigned peer = 0; peer < 8; ++peer)
            while (page[24 + peer] < epoch - 1) {}
    page[lane] = *a;
    page[8 + lane] = *b;
    page[16 + lane] = epoch;
    for (unsigned peer = 0; peer < 8; ++peer)
        while (page[16 + peer] < epoch) {}
    *a = *b = 0;
    for (unsigned peer = 0; peer < 8; ++peer) {
        *a = max ? umax(*a, page[peer]) : *a + page[peer];
        *b += page[8 + peer];
    }
    page[24 + lane] = epoch;
}
#endif

/* Fixed-point online attention with native EXP and RCP. Q16 exponents and
 * the Q1.15 SIN/COS path are deliberately measured against C21B Q24. */
INLINE void attention(unsigned lane, unsigned head)
{
    const unsigned length = PTR(uint32_t, C22_ARGS)[1], group = head / 7;
    const volatile int32_t *q = PTR(int32_t, C22_NL_IN) + head * 64;
    int32_t query[8];
    int64_t mix[8] = {0};
    int32_t peak = -(1 << 26);
    uint32_t total = 0;
    for (unsigned d = 0; d < 8; ++d)
        query[d] = q[d * 8 + lane];
    for (unsigned p = 0; p < length; ++p) {
        const unsigned record = C22_KV + p * C22_KV_BYTES + group * 68;
        const volatile int8_t *k = PTR(int8_t, record);
        const volatile int8_t *v = PTR(int8_t, record + 136);
        const int32_t ks = *PTR(int32_t, record + 64);
        const int32_t vs = *PTR(int32_t, record + 200);
        int32_t dot_hi = 0, dot_lo = 0;
        for (unsigned d = 0; d < 8; ++d) {
            const int32_t q16 = query[d];
            const int8_t code = k[d * 8 + lane];
            dot_hi += (q16 >> 8) * code;
            dot_lo += (q16 & 255) * code;
        }
#ifdef C22_PORTABLE_COLLECTIVE
        uint32_t hi_bits = (uint32_t)dot_hi, lo_bits = (uint32_t)dot_lo;
        exchange(head, lane, p + 1, 0, &hi_bits, &lo_bits);
        const int64_t hi = (int32_t)hi_bits, lo = (int32_t)lo_bits;
#else
        const int64_t hi = (int32_t)valence_warp_sum(dot_hi, 0);
        const int64_t lo = (int32_t)valence_warp_sum(dot_lo, 0);
#endif
        const int32_t score = round_shift((hi * 256 + lo) * ks, 19);
        const int32_t next = score > peak ? score : peak;
        const uint32_t prior = valence_exp_broadcast_q16((uint32_t)(peak - next), 0);
        const uint32_t weight = valence_exp_broadcast_q16((uint32_t)(score - next), 0);
        total = (uint32_t)(((uint64_t)total * prior + 32768u) >> 16) + weight;
        peak = next;
        for (unsigned d = 0; d < 8; ++d) {
            const int32_t value = v[d * 8 + lane] * vs;
            const int64_t old = mix[d];
            mix[d] = (old >> 16) * prior + (((uint32_t)old & 65535u) * prior >> 16) +
                     (int64_t)value * weight;
        }
    }
    const uint32_t inv = valence_rcp_broadcast_q16(total, 0);
    for (unsigned d = 0; d < 8; ++d)
        PTR(int32_t, C22_NL_Q16)[head * 64 + d * 8 + lane] = round_shift(mix[d] * inv, 32);
    reconverge();
    /* Two-dimensional A8 output: each lane owns every eighth value. */
    const unsigned base = head * 64;
    uint32_t local_peak = 0;
    for (unsigned d = 0; d < 8; ++d)
        local_peak = umax(local_peak, magnitude(PTR(int32_t, C22_NL_Q16)[base + d * 8 + lane]));
#ifdef C22_PORTABLE_COLLECTIVE
    uint32_t unused = 0;
    exchange(head, lane, length + 1, 1, &local_peak, &unused);
    const uint32_t scale = umax(1, (local_peak + 63u) / 127u);
#else
    const uint32_t scale = umax(1, (valence_warp_max(local_peak, 0) + 63u) / 127u);
#endif
    for (unsigned d = 0; d < 8; ++d) {
        const unsigned at = base + d * 8 + lane;
        const int32_t value = PTR(int32_t, C22_NL_Q16)[at];
        const uint32_t quant = umin((magnitude(value) + scale / 2) / scale, 127);
        PTR(int8_t, C22_A8)[at] = (int8_t)(value < 0 ? -quant : quant);
    }
    if (!lane)
        PTR(uint32_t, C22_SCALE)[head] = scale;
}

typedef struct { int32_t score; uint32_t id; } winner;

INLINE winner better(winner a, winner b)
{
    return b.score > a.score || (b.score == a.score && b.id < a.id) ? b : a;
}

INLINE void top_scan(unsigned lane, unsigned warp)
{
    const volatile uint32_t *args = PTR(uint32_t, C22_ARGS);
    const unsigned first = args[0], count = args[1];
    const volatile int32_t *x = PTR(int32_t, C22_TOP_INPUT);
    winner a = {INT32_MIN, UINT32_MAX};
    winner b = a;
    for (unsigned i = 8 * warp + lane; i < count; i += 64) {
        const winner item = {x[i], first + i};
        a = better(a, item);
        if (item.id != 151643 && item.id != 151645)
            b = better(b, item);
    }
    volatile winner *row = PTR(winner, C22_TOP_PARTIAL) + 2 * (8 * warp + lane);
    row[0] = a;
    row[1] = b;
}

INLINE void top_merge(void)
{
    volatile winner *result = PTR(winner, C22_TOP_RESULT);
    const volatile winner *partial = PTR(winner, C22_TOP_PARTIAL);
    const unsigned first = PTR(uint32_t, C22_ARGS)[0];
    for (unsigned k = 0; k < 2; ++k) {
        winner best = first ? result[k] : (winner){INT32_MIN, UINT32_MAX};
        for (unsigned w = 0; w < 64; ++w)
            best = better(best, partial[2 * w + k]);
        result[k] = best;
    }
}

/* a2 is the warp number in a standalone job. Reserve 256 bytes/lane. */
__asm__(".section .text.entry,\"ax\"\n"
        ".global run\nrun:\ncsrrs sp,0xcc3,x0\nslli t0,a2,3\nadd sp,sp,t0\n"
        "slli sp,sp,8\nli t0,0x3c100\nadd sp,sp,t0\njal x0,c22_kernel\n.previous\n");

__attribute__((used, noreturn))
void c22_kernel(unsigned operation, unsigned index, unsigned warp)
{
    const unsigned lane = lane_index();
    switch (operation) {
    case C22_NORM_STATS: stats(lane); break;
    case C22_NORM_MERGE: stats_merge(); break;
    case C22_NORM_A8: norm_or_swiglu(warp * 8 + lane, 64, 1); break;
    case C22_SWIGLU_A8: norm_or_swiglu(warp * 8 + lane, 64, 0); break;
    case C22_ROPE: rope(lane, index); break;
    case C22_APPEND: append(lane); break;
    case C22_ATTN: attention(lane, index); break;
    case C22_TOP_SCAN: top_scan(lane, warp); break;
    case C22_TOP_MERGE: top_merge(); break;
    }
    __asm__ volatile("ebreak" ::: "memory");
    __builtin_unreachable();
}

/* Minimal compiler support for the RV32 freestanding build. */
void *memset(void *dest, int value, __SIZE_TYPE__ size)
{
    volatile unsigned char *out = dest;
    for (__SIZE_TYPE__ i = 0; i < size; ++i)
        out[i] = (unsigned char)value;
    return dest;
}

uint64_t __ashldi3(uint64_t value, unsigned shift)
{
    const uint32_t lo = (uint32_t)value, hi = (uint32_t)(value >> 32);
    if (!shift)
        return value;
    if (shift >= 32)
        return (uint64_t)(lo << (shift - 32)) << 32;
    return ((uint64_t)((hi << shift) | (lo >> (32 - shift))) << 32) | (lo << shift);
}
