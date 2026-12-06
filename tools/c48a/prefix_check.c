/* Independent P5-M2 control/retirement checker. Input is little-endian PFX1. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { BEGIN=1, B_OK, B_FAIL, VERIFY_FINAL, SELECT, DISCARD, DRAIN, LEGACY };
enum { OK=0, BAD=1, STALE=2, WAITING=3, FAULT=4 };
enum { IDLE, VERIFYING, READY, FAILED, DRAINING };

struct pfx {
    uint32_t phase, cookie, active, position, token, kv, mask, pending, m, cap;
    uint32_t base, result[4];
};

static uint32_t get32(const unsigned char *p)
{
    return (uint32_t)p[0]|(uint32_t)p[1]<<8|(uint32_t)p[2]<<16|(uint32_t)p[3]<<24;
}

static uint32_t apply(struct pfx *p,uint32_t op,uint32_t cookie,uint32_t a,uint32_t b)
{
    if(op==BEGIN){
        if(p->phase!=IDLE) return WAITING;
        if(!cookie || cookie<=p->cookie || a<2 || a>p->cap || p->position>2048u-a) return BAD;
        p->cookie=cookie;
        p->phase=VERIFYING;
        p->m=a;
        p->pending=(1u<<a)-1u;
        p->mask=0;
        p->base=b;
        return OK;
    }
    if(op==LEGACY) return p->phase==IDLE ? OK : WAITING; /* legacy register write gated */
    if(cookie!=p->cookie) return STALE;
    switch(op){
    case B_OK:
    case B_FAIL:
        if((p->phase!=VERIFYING && p->phase!=DRAINING && p->phase!=FAILED) ||
           a>=p->m || !(p->pending&(1u<<a))) return BAD;
        p->pending&=~(1u<<a);
        if(op==B_FAIL && p->phase!=DRAINING) p->phase=FAILED;
        if(p->phase==VERIFYING) p->mask|=1u<<a;
        return OK;
    case VERIFY_FINAL:
        if(p->phase==FAILED) return FAULT;
        if(p->phase!=VERIFYING || p->pending) return WAITING;
        if(p->mask!=(1u<<p->m)-1u || a>=248320u || b>=248320u || a+3>=248320u) return BAD;
        /* Fixtures encode mailbox winner[p] as winner[1]+p-1. */
        for(unsigned i=0;i<p->m;i++) p->result[i]=a+i;
        p->phase=READY;
        return OK;
    case SELECT:
        if(p->phase==FAILED) return FAULT;
        if(p->phase!=READY || p->pending) return WAITING;
        if(a<1 || a>p->m || !(p->mask&(1u<<(a-1))) || b!=p->result[a-1]) return BAD;
        p->active=p->base+a-1;
        p->kv^=1u;
        p->position+=a;
        p->token=b;
        p->phase=IDLE;
        return OK;
    case DISCARD:
        if(p->phase==IDLE) return BAD;
        p->phase=DRAINING;
        return OK;
    case DRAIN:
        if(p->phase!=DRAINING || p->pending) return WAITING;
        p->phase=IDLE;
        return OK;
    default:
        return BAD;
    }
}

int main(int argc,char **argv)
{
    if(argc!=2) return 2;
    FILE *f=fopen(argv[1],"rb");
    unsigned char raw[40];
    if(!f || fread(raw,1,12,f)!=12 || memcmp(raw,"PFX1",4) || get32(raw+4)!=1) return 2;
    const unsigned cases=get32(raw+8);
    if(!cases || cases>1024) return 2;
    unsigned checked=0;
    for(unsigned i=0;i<cases;i++){
        if(fread(raw,1,24,f)!=24) return 2;
        const unsigned n=get32(raw+20);
        struct pfx p={.active=get32(raw),.position=get32(raw+4),.token=get32(raw+8),
                      .kv=get32(raw+12),.cap=get32(raw+16)};
        if(n>64 || p.cap<2 || p.cap>4) return 2;
        for(unsigned j=0;j<n;j++){
            if(fread(raw,1,sizeof(raw),f)!=sizeof(raw)) return 2;
            const uint32_t out=apply(&p,get32(raw),get32(raw+4),get32(raw+8),get32(raw+12));
            if(out!=get32(raw+16) || p.active!=get32(raw+20) || p.position!=get32(raw+24) ||
               p.token!=get32(raw+28) || p.kv!=get32(raw+32) || p.phase!=get32(raw+36)){
                fprintf(stderr,"prefix case %u event %u failed: return=%u phase=%u active=%u pos=%u\n",
                        i,j,out,p.phase,p.active,p.position);
                return 1;
            }
            checked++;
        }
    }
    if(fgetc(f)!=EOF || ferror(f) || fclose(f)) return 2;
    printf("PASS PFX1 %u cases, %u ordered retire/commit operations\n",cases,checked);
    return 0;
}
