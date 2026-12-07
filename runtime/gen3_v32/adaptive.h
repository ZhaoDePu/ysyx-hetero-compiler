#ifndef VALENCE_GEN3_ADAPTIVE_H
#define VALENCE_GEN3_ADAPTIVE_H

#include <stdint.h>
#include <string.h>

enum mtp_policy { MTP_AUTO, MTP_ALWAYS, MTP_OFF };
struct mtp_sample { double ratio; unsigned tokens; };
struct mtp_control {
    enum mtp_policy policy;
    struct mtp_sample sample[8];
    double base_at_zero;
    unsigned next,used,seen_m1,probe_at,probe_streak,switches;
    int enabled,probing,last,p6a;
};

static inline int mtp_policy_parse(const char *value,enum mtp_policy *out)
{
    if(!strcmp(value,"auto")) *out=MTP_AUTO;
    else if(!strcmp(value,"always")) *out=MTP_ALWAYS;
    else if(!strcmp(value,"off")) *out=MTP_OFF;
    else return -1;
    return 0;
}

static inline double mtp_pos_cost(const struct mtp_control *c)
{
    return c->p6a?0.04719:0.124;
}

static inline double mtp_tau_prior(const struct mtp_control *c,unsigned hidden,unsigned pos)
{
    const double effective_pos=pos*mtp_pos_cost(c)/0.124;
    return hidden==2048 ? 1.46+0.00033*effective_pos : 1.77+0.00022*effective_pos;
}

static inline double mtp_m1_ms(const struct mtp_control *c,unsigned hidden,unsigned pos)
{
    return (c->seen_m1?c->base_at_zero:(hidden==2048?85.3:41.2))+mtp_pos_cost(c)*pos;
}

static inline int mtp_choose(struct mtp_control *c,unsigned hidden,unsigned pos)
{
    c->probing=0;
    if(c->policy!=MTP_AUTO) return c->policy==MTP_ALWAYS;
    if(!c->seen_m1) return 0;
    if(!c->used && !c->enabled && !c->probe_at && mtp_tau_prior(c,hidden,pos)>=2.0)
        c->probe_at=pos+64;
    if(c->enabled || (!c->used && !c->probe_at)) return 1;
    if(pos>=c->probe_at){
        c->probing=1;
        return 1;
    }
    return 0;
}

static inline void mtp_observe(struct mtp_control *c,unsigned hidden,unsigned pos,
                               int spec,unsigned accepted,double ms)
{
    if(c->last && c->last!=1+spec) c->switches++;
    c->last=1+spec;
    if(c->policy!=MTP_AUTO || !accepted || !(ms>0.0)) return;
    if(!spec){
        double zero=ms-mtp_pos_cost(c)*pos;
        if(zero<15.0) zero=15.0;
        c->base_at_zero=c->seen_m1?0.8*c->base_at_zero+0.2*zero:zero;
        c->seen_m1++;
        return;
    }
    const double ratio=ms/mtp_m1_ms(c,hidden,pos);
    if(c->probing){
        if(ratio<0.96*accepted){
            if(++c->probe_streak==2){
                c->enabled=1;
                c->used=c->next=c->probe_streak=0;
            }
            c->probe_at=pos+12;
        }else{
            c->probe_streak=0;
            c->probe_at=pos+(pos>=256?64:32);
        }
        return;
    }
    c->enabled=1;
    c->sample[c->next]=(struct mtp_sample){ratio,accepted};
    c->next=(c->next+1)%8;
    if(c->used<8) c->used++;
    /* One rejected deep probe can be very expensive. Stop early on a clear
     * loss, and continue to use the rolling window for smaller changes. */
    if(pos>=256 && accepted==1 && ratio>=1.18){
        c->enabled=0;
        c->probe_at=pos+64;
        return;
    }
    if(c->used>=3){
        double elapsed=0;
        unsigned kept=0;
        for(unsigned i=0;i<c->used;i++){
            elapsed+=c->sample[i].ratio;
            kept+=c->sample[i].tokens;
        }
        if(elapsed>=1.03*kept){
            c->enabled=0;
            c->probe_at=pos+32;
        }
    }
}

#endif
