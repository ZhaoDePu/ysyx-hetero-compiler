/* Positive FP16/E8M0 decode and Wave 1 integer accumulation in Q16 units. */
typedef struct { unsigned mant; int exp; } half_scale;

static inline half_scale half_decode(unsigned bits)
{
    const unsigned e=bits>>10;
    return (half_scale){((bits&1023)+(e?1024:0))*16, (int)e-(e?15:14)};
}

static inline half_scale activation_scale(unsigned q16)
{
    /* Round the Q16 integer scale to the FP16 significand. */
    if (q16<4) return (half_scale){q16*4096,-14};
    int shift=0;
    unsigned m=q16;
    while (m<1024) { m<<=1; --shift; }
    while (m>=2048) { m>>=1; ++shift; }
    if (shift>0) {
        const unsigned frac=q16&((1u<<shift)-1), halfway=1u<<(shift-1);
        m+=frac>halfway || (frac==halfway && (m&1));
    }
    if (m==2048) { m=1024; ++shift; }
    return (half_scale){m*16,shift-6};
}

static inline int64_t scale_term(int dot, half_scale a, half_scale w, int mx)
{
    unsigned m;
    int exponent;
    if (mx) {
        m=a.mant;
        exponent=a.exp+w.exp-1;
    } else {
        const unsigned raw=a.mant*w.mant;
        const unsigned hi=raw>>29;
        m=(raw+(8192u<<hi))>>(14+hi);
        const unsigned bumped=m>=32768;
        if (bumped) m=16384;
        exponent=a.exp+w.exp+(int)hi+(int)bumped;
    }
    const int shift=-2-exponent;
    uint64_t p=(uint64_t)(dot<0 ? -(int64_t)dot : dot)*m;
    if (!p || shift>=40) return 0;
    if (shift>0) p=(p+(UINT64_C(1)<<(shift-1)))>>shift;
    if (shift<0) {
        const unsigned s=(unsigned)-shift;
        const uint64_t limit=(UINT64_C(1)<<48)-(dot>=0);
        if (s>48 || p>(limit>>s))
            return dot<0 ? -(INT64_C(1)<<48) : (INT64_C(1)<<48);
        p<<=s;
    }
    return dot<0 ? -(int64_t)p : (int64_t)p;
}

static inline int64_t acc48(int64_t v)
{
    const int64_t lim=INT64_C(1)<<47;
    return v < -lim ? -lim : v >= lim ? lim-1 : v;
}
