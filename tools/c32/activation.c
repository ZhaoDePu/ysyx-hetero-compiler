
/* C26's G64 contract lowered to G15D-compatible unsigned integer arithmetic. */
#include <stdint.h>

static inline uint32_t q16_magnitude(uint32_t binary32)
{
    const unsigned e=(binary32>>23)&255u;
    const uint32_t mant=(binary32&UINT32_C(0x7fffff))|UINT32_C(0x800000);
    const unsigned right=(134u-e)&31u;
    const uint32_t a=mant<<((e-134u)&31u);
    const uint32_t b=(mant+(UINT32_C(1)<<((right-1u)&31u)))>>right;
    const uint32_t left_mask=0u-(e>=134u);
    const uint32_t sat_mask=0u-(e>=142u);
    const uint32_t formed=((a&left_mask)|(b&~left_mask))&(0u-(e>=110u));
    return (formed&~sat_mask)|(UINT32_C(2147483584)&sat_mask);
}

static uint32_t div127(uint32_t x)
{
    uint32_t result=0;
    for (uint32_t d=UINT32_C(127)<<24, bit=UINT32_C(1)<<24; bit; d>>=1,bit>>=1)
    {
        const uint32_t mask=0u-(x>=d);
        x-=d&mask;
        result|=bit&mask;
    }
    return result;
}

static uint32_t saturated_quotient(uint32_t x,uint32_t step)
{
    uint32_t result=0;
    for (uint32_t d=step<<6,bit=64; bit; d>>=1,bit>>=1)
    {
        const uint32_t mask=0u-(x>=d);
        x-=d&mask;
        result|=bit&mask;
    }
    return result;
}

static uint32_t scale_fp16(uint32_t step)
{
    if (step<4) return step<<8;
    uint32_t m=step;
    unsigned e=9;
    unsigned shift=0;
    while (m<1024) { m<<=1; --e; }
    while (m>=2048) { m>>=1; ++e; ++shift; }
    if (shift) {
        const uint32_t half=UINT32_C(1)<<(shift-1u);
        const uint32_t frac=step&((half<<1)-1u);
        if (frac>half || (frac==half && (m&1u))) ++m;
    }
    if (m==2048) { m=1024; ++e; }
    return (e<<10)|(m&1023);
}

/* Sources and outputs in 32-bit little endian words. Only the active M=1
 * row is written, two words per 64 B A line and one word in the scale line.
 * The caller owns the padding, and submissions cannot alias another row. */
int c32_pack(const uint32_t *input,uint32_t *panel,uint32_t *scale)
{
    uint32_t peak=0;
    for (unsigned i=0;i<64;++i) {
        const uint32_t v=input[i];
        if (((v>>23)&255u)==255u) return -1;
        const uint32_t mag=q16_magnitude(v);
        const uint32_t largest=0u-(mag>peak);
        peak=(mag&largest)|(peak&~largest);
    }
    uint32_t step=div127(peak+63u);
    if (!step) step=1;
    for (unsigned g=0;g<16;++g) {
        uint32_t value=0;
        for (unsigned i=0;i<4;++i) {
            const uint32_t word=input[4*g+i];
            uint32_t code=saturated_quotient(q16_magnitude(word)+(step>>1),step);
            const uint32_t sign=0u-(word>>31);
            code=(code^sign)-sign;
            value|=(code&255u)<<(8*i);
        }
        panel[(g>>1)*16+(g&1)]=value;
    }
    *scale=scale_fp16(step);
    return 0;
}

#ifdef VALENCE_G15D
/* Header: groups, SRAM input byte offset, A byte offset, first scale offset,
 * with a fixed three-line stride. Offsets are relative to the SC descriptor's Bank-3 base.
 * EBREAK retires the lane. A nonfinite value writes a poison scale. */
void c32_sc_run(unsigned lane)
{
    const volatile uint32_t *header=(const volatile uint32_t *)(uintptr_t)0x20;
    const unsigned groups=header[0], in=header[1], out=header[2], sc=header[3];
    for (unsigned i=lane;i<groups;i+=32) {
        uint32_t *scale=(uint32_t *)(uintptr_t)(sc+(i<<7)+(i<<6));
        if (c32_pack((const uint32_t *)(uintptr_t)(in+(i<<8)),
                     (uint32_t *)(uintptr_t)(out+(i<<9)),scale))
            *scale=UINT32_C(0x7e00);
    }
}
#endif
