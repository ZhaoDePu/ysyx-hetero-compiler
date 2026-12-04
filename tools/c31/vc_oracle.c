
#define main c31_unused_frozen_fixture_main
#include "vc_golden.c"
#undef main

void c31_rms(const uint32_t *x, const uint32_t *gamma, unsigned n,
             uint32_t reciprocal_dimension, uint32_t epsilon, uint32_t *out)
{
    uint32_t power=0;
    for (unsigned from=0; from<n; from+=16)
        power=add(power,dot(x+from,x+from));
    const uint32_t gain=sfu(1,add(mul(power,reciprocal_dimension),epsilon));
    for (unsigned i=0; i<n; ++i)
        out[i]=mul(mul(x[i],gain),gamma[i]);
}
