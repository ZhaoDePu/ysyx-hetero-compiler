/* G11B kernels use page 0 without XOR. The host owns and fences each tile. */
#include "c20_g11b_layout.h"
#include "valence_sc_g11.h"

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

#if C20_KERNEL == 0 || C20_KERNEL == 3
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

#if C20_KERNEL == 3
/* Use one physical eight-lane cohort for the global reduction. A separate
   job consumes its scalar statistics after the shared barrier. */
INLINE void stats(unsigned lane)
{
    volatile const int32_t *x = PTR(int32_t, C20_NORM_IN);
    volatile uint32_t *scratch = PTR(uint32_t, C20_NORM_STATS);
    uint64_t sum = 0;
    for (unsigned i = lane; i < C20_HIDDEN; i += 8) {
        const int32_t v = x[i];
        sum += (int64_t)v * v;
    }
    reconverge();
    const uint64_t s0 = valence_warp_sum((uint32_t)sum & 65535u, 0);
    const uint64_t s1 = valence_warp_sum((uint32_t)sum >> 16, 0);
    const uint64_t s2 = valence_warp_sum((uint32_t)(sum >> 32) & 65535u, 0);
    const uint64_t s3 = valence_warp_sum((uint32_t)(sum >> 48), 0);
    const uint64_t total = s0 + (s1 << 16) + (s2 << 32) + (s3 << 48);
    const uint32_t root = sqrt_exact(mean_square(total) + 4295u);
    if (!lane) {
        const uint64_t inv = reciprocal(root);
        scratch[0] = root;
        scratch[1] = (uint32_t)inv;
        scratch[2] = (uint32_t)(inv >> 32);
    }
}
#else
/* Each lane owns one complete G64 quantization group. The scale and words
   can be emitted independently of when the other physical core arrives. */
INLINE void norm(unsigned lane)
{
    if (lane >= C20_HIDDEN / 64u)
        return;
    volatile const int32_t *x = PTR(int32_t, C20_NORM_IN);
    volatile const int32_t *gamma = PTR(int32_t, C20_NORM_GAMMA);
    volatile int32_t *out = PTR(int32_t, C20_NORM_Q16);
    volatile uint32_t *scales = PTR(uint32_t, C20_NORM_SCALE);
    volatile uint32_t *a8 = PTR(uint32_t, C20_A8);
    volatile const uint32_t *scratch = PTR(uint32_t, C20_NORM_STATS);
    const uint32_t root = scratch[0];
    const uint64_t inv = ((uint64_t)scratch[2] << 32) | scratch[1];
    const unsigned base = lane * 64u;
    uint32_t peak = 0;
    for (unsigned i = base; i < base + 64; ++i) {
        const int32_t v = normalize(x[i], gamma[i], root, inv);
        out[i] = v;
        peak = umax(peak, magnitude(v));
    }
    const uint32_t scale = umax(1, (peak + 63u) / 127u);
    scales[lane] = scale;
    const uint32_t reciprocal32 = UINT32_MAX / scale;
    for (unsigned i = base; i < base + 64; i += 4) {
        uint32_t packed = 0;
        for (unsigned b = 0; b < 4; ++b) {
            const int32_t v = out[i + b];
            const uint32_t n = magnitude(v) + scale / 2u;
            uint32_t q = (uint32_t)(((uint64_t)n * reciprocal32) >> 32);
            q += n - q * scale >= scale;
            q = umin(q, 127);
            const uint32_t neg = 0u - ((uint32_t)v >> 31);
            packed |= (((q ^ neg) - neg) & 255u) << (8u * b);
        }
        a8[i / 4] = packed;
    }
}
#endif
#elif C20_KERNEL == 1
INLINE void softmax(unsigned lane)
{
    if (lane >= C20_HEADS)
        return;
    volatile const uint32_t *header = PTR(uint32_t, C20_HEADER);
    volatile const uint32_t *exp = PTR(uint32_t, C20_LUT);
    const unsigned count = header[0];
    const unsigned stride = (count + 15u) & ~15u;
    const int approximate = header[1] != 0;
    volatile int32_t *row = PTR(int32_t, C20_TILE) + lane * stride;
    volatile uint64_t *total = PTR(uint64_t, C20_SOFT_META);
    int32_t high = INT32_MIN;
    for (unsigned i = 0; i < count; ++i) {
        const uint32_t a = (uint32_t)row[i] ^ 0x80000000u;
        high = (int32_t)(umax((uint32_t)high ^ 0x80000000u, a) ^ 0x80000000u);
    }
    uint64_t sum = 0;
    for (unsigned i = 0; i < count; ++i) {
        const unsigned delta = (unsigned)high - (unsigned)row[i];
        uint32_t weight = 0;
        if (approximate) {
            const int32_t arg = delta > 262144 ? -262145 : -(int32_t)delta;
            weight = valence_exp_q16((uint32_t)arg, 0) << 8;
        } else if (delta < 1048576u) {
            const unsigned idx = delta >> 8, frac = delta & 255u;
            weight = delta ? (exp[idx] * (256u - frac) + exp[idx + 1] * frac + 128u) >> 8 : exp[0];
        }
        row[i] = (int32_t)weight;
        sum += weight;
    }
    total[lane] = sum;
}
#elif C20_KERNEL == 2
INLINE uint32_t reduce_id(int32_t x, int32_t best, uint32_t at)
{
    uint32_t value = x == best ? ~at : 0;
    reconverge();
    return ~valence_warp_max(value ^ 0x80000000u, 0) ^ 0x80000000u;
}

INLINE void top(unsigned lane)
{
    volatile const uint32_t *header = PTR(uint32_t, C20_HEADER);
    const unsigned count = header[0], first = header[1];
    volatile const int32_t *tile = PTR(int32_t, C20_TILE);
    volatile int32_t *result = PTR(int32_t, C20_TOP_RESULT);
    int32_t a = INT32_MIN, b = INT32_MIN;
    uint32_t ai = UINT32_MAX, bi = UINT32_MAX;
    for (unsigned i = lane; i < count; i += 8) {
        const int32_t x = tile[i];
        const unsigned id = first + i;
        if (x > a || (x == a && id < ai)) {
            a = x;
            ai = id;
        }
        if (id != C20_STOP0 && id != C20_STOP1 && (x > b || (x == b && id < bi))) {
            b = x;
            bi = id;
        }
    }
    reconverge();
    const int32_t ma = (int32_t)valence_warp_max((uint32_t)a, 0);
    const int32_t mb = (int32_t)valence_warp_max((uint32_t)b, 0);
    const uint32_t ia = reduce_id(a, ma, ai), ib = reduce_id(b, mb, bi);
    if (!lane) {
        if (!first || ma > result[0]) {
            result[0] = ma;
            result[1] = (int32_t)ia;
        }
        if (!first || mb > result[2]) {
            result[2] = mb;
            result[3] = (int32_t)ib;
        }
    }
}
#endif

/* Lay out a private stack per lane. The entry itself has no compiler prologue. */
__asm__(".section .text.entry,\"ax\"\n"
        ".global run\nrun:\ncsrrs sp,0xcc3,x0\nslli sp,sp,8\n"
        "lui t0,0x3f\nadd sp,sp,t0\naddi sp,sp,256\njal x0,c20_kernel\n.previous\n");
__attribute__((used, noreturn))
void c20_kernel(void)
{
    const unsigned lane = lane_index();
#if C20_KERNEL == 0
    norm(lane);
#elif C20_KERNEL == 1
    softmax(lane);
#elif C20_KERNEL == 3
    stats(lane);
#else
    top(lane);
#endif
    __asm__ volatile("ebreak" ::: "memory");
    __builtin_unreachable();
}
