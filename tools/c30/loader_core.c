#include "loader_core.h"
#include "ps_relay.h"
#include <string.h>

enum c30_profile c30_select_plan(uint32_t magic,uint32_t abi,uint32_t caps,uint32_t required_caps)
{
    const uint32_t gen22=UINT32_C(0x1f77);
    if(magic!=C30_MAGIC || abi>>16!=2 || (caps&required_caps)!=required_caps)
        return C30_AUTO;
    if((abi&0xffffu)>=2 && (caps&gen22)==gen22) return C30_GEN22;
    if(abi==C30_ABI && (caps&255u)==255u) return C30_P2C;
    if(abi==C30_ABI && caps==63u) return C30_P2B;
    return C30_AUTO;
}

int c30_identify(uint32_t magic,uint32_t abi,uint32_t caps,uint32_t geom,
                 enum c30_profile required,enum c30_profile *found)
{
    (void)geom;
    enum c30_profile got=c30_select_plan(magic,abi,caps,0);
    if((got!=C30_P2C && got!=C30_P2B) || (required!=C30_AUTO && required!=got))
        return -1;
    *found=got;
    return 0;
}

int c30_window_limit(uint64_t base,uint64_t bytes,uint64_t *inclusive_limit)
{
    if (base<C30_DDR_BASE || (base&63u) || !bytes || (bytes&63u) ||
        base-C30_DDR_BASE>=C30_DDR_SIZE ||
        bytes>C30_DDR_SIZE-(base-C30_DDR_BASE)) return -1;
    *inclusive_limit=base+bytes-1u;
    return 0;
}

int c30_clock_hz(const char *clock,uint32_t *hz)
{
    if (!strcmp(clock,"145")) *hz=145000000u;
    else if (!strcmp(clock,"149.976")) *hz=149976000u;
    else if (!strcmp(clock,"150")) *hz=150000000u;
    else if (!strcmp(clock,"166.665")) *hz=166665000u;
    else if (!strcmp(clock,"200")) *hz=200000000u;
    else return -1;
    return 0;
}

int c30_measure(uint32_t hz,uint64_t cycles,uint64_t tokens,uint64_t read_bytes,
                uint64_t write_bytes,struct c30_metrics *out)
{
    if (!cycles || (hz!=145000000u && hz!=149976000u && hz!=150000000u && hz!=166665000u && hz!=200000000u)) return -1;
    out->milliseconds=(double)cycles*1000./hz;
    const double per_cycle=(double)hz/(double)cycles;
    out->tokens_per_second=(double)tokens*per_cycle;
    out->read_gbps=(double)read_bytes*per_cycle/1e9;
    out->write_gbps=(double)write_bytes*per_cycle/1e9;
    return 0;
}

int c30_completion(uint32_t expected,uint32_t epoch,uint32_t status)
{
    if (!expected || epoch>expected) return -2;
    if (epoch<expected) return 0;
    if (status&20u) return -1;
    return (status&11u)==10u;
}

int c30_next_token(uint32_t expected,uint32_t epoch,uint32_t status,
                   const uint8_t frame[256],uint32_t *token,uint32_t *score)
{
    if (c30_completion(expected,epoch,status)!=1) return -1;
    return c29_top1(frame,token,score);
}
