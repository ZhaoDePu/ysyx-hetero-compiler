#include "runner.h"
#include <string.h>

#define LOGICAL UINT64_C(0x800000000)
#define LOW UINT64_C(0x40000000)
#define HIGH LOGICAL

struct parser {
    uint64_t base, span;
    uint32_t write_lo, write_hi, tied;
    const uint8_t *src;
    uint8_t *out;
    size_t at, to, end;
};

static uint32_t u32(const uint8_t *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1]<<8 | (uint32_t)p[2]<<16 | (uint32_t)p[3]<<24;
}

static void p32(uint8_t *p, uint32_t x)
{
    for(unsigned i=0;i<4;++i) p[i]=(uint8_t)(x>>(i*8));
}

int c36_window(uint64_t base,uint64_t bytes,uint64_t *last)
{
    uint64_t limit;
    if(base>=LOW && base<LOW+0x20000000u) limit=LOW+0x20000000u;
    else if(base>=HIGH && base<HIGH+0x60000000u) limit=HIGH+0x60000000u;
    else return -1;
    if(!bytes || (base|bytes)&4095u || bytes>limit-base) return -1;
    *last=base+bytes-1;
    return 0;
}

static uint32_t slice(const uint32_t w[8],unsigned bit,unsigned width)
{
    uint64_t v=(uint64_t)w[bit/32]>>(bit%32);
    if(bit%32+width>32) v|=(uint64_t)w[bit/32+1]<<(32-bit%32);
    return (uint32_t)(v&((UINT64_C(1)<<width)-1u));
}

static int read_word(struct parser *p,uint32_t *v)
{
    if(p->at+4>p->end) return -1;
    *v=u32(p->src+p->at);
    p->at+=4;
    return 0;
}

static int write_word(struct parser *p,uint32_t v)
{
    if(p->to+4>C36_NPC_BYTES) return -1;
    p32(p->out+p->to,v);
    p->to+=4;
    return 0;
}

static int patch(struct parser *p,unsigned queue,uint32_t w[8],uint64_t stride,
                 unsigned count,unsigned tied)
{
    uint64_t seg,first,limit,last_delta,ofs;
    if(queue>4 || !count) return -1;
    if(queue>2) return 0;
    if(slice(w,230,26)) return -1;
    seg=(uint64_t)(w[1]&65535u)<<32|w[0];
    ofs=slice(w,48,32);
    if(seg<LOGICAL || seg-LOGICAL>=p->span || (seg|ofs)&63u) return -1;
    first=seg-LOGICAL+ofs+tied;
    last_delta=(count-1)*stride;
    limit=first+last_delta+64u*(1u+slice(w,102,12))
          +(uint64_t)slice(w,114,12)*slice(w,138,24)
          +(uint64_t)slice(w,126,12)*slice(w,162,24);
    if(first>=p->span || limit>p->span || (p->base+(seg-LOGICAL)+last_delta+tied)>>32!=(p->base+(seg-LOGICAL))>>32)
        return -1;
    if(queue==2 && (first<p->write_lo || limit>p->write_hi)) return -1;
    seg=p->base+(seg-LOGICAL);
    w[0]=(uint32_t)seg;
    w[1]=(w[1]&0xffff0000u)|(uint32_t)(seg>>32);
    return 0;
}

static int command(struct parser *p,uint32_t pre,int sparse,uint64_t stride,
                   unsigned count,unsigned tied)
{
    uint32_t w[8]={0};
    unsigned queue=pre&7u;
    if((sparse && (pre&~UINT32_C(0x7fc07))) || (!sparse && pre>7u)) return -1;
    for(unsigned i=0;i<8;++i)
        if((!sparse || (pre&(1u<<(18-i)))) && read_word(p,w+i)) return -1;
    if(patch(p,queue,w,stride,count,tied)) return -1;
    if(sparse) {
        pre=0x400u|queue;
        for(unsigned i=0;i<8;++i) if(w[i]) pre|=1u<<(18-i);
    }
    if(write_word(p,pre)) return -1;
    for(unsigned i=0;i<8;++i)
        if((!sparse || w[i]) && write_word(p,w[i])) return -1;
    return 0;
}

static int scan(struct parser *p)
{
    while(p->at<p->end) {
        uint32_t pre,stride,next;
        if(read_word(p,&pre)) return -1;
        switch((pre>>8)&7u) {
        case 0:
        case 4:
            if(command(p,pre,(pre&0x400u)!=0,0,1,0)) return -1;
            break;
        case 2:
            if((pre&~0x27fu) || !(pre&127u) || write_word(p,pre)) return -1;
            break;
        case 6:
        case 7: {
            unsigned n=pre&255u, q=(pre&256u) ? 3u:4u;
            if(pre>0x7ffu || !n || read_word(p,&stride) || !stride || (stride&63u)
               || write_word(p,pre) || write_word(p,stride)) return -1;
            for(unsigned i=0;i<3;++i) {
                if(read_word(p,&next) || next!=(i==2 ? q:i)
                   || command(p,next,0,stride,n,i<2 && q==3 ? p->tied:0)) return -1;
            }
            break;
        }
        default: return -1;
        }
    }
    return 0;
}

int c36_relocate(const uint8_t *src,size_t n,uint8_t *out,size_t *written,
                 uint64_t base,uint64_t span,uint32_t dest,uint32_t bytes,uint32_t tied)
{
    uint64_t last;
    if(n<1088 || n>C36_NPC_BYTES || (n&3u) || c36_window(base,span,&last)
       || dest>span || !bytes || bytes>span-dest) return -1;
    const unsigned begin=u32(src+1024), end=u32(src+1028), param=u32(src+1032);
    if(begin!=1088 || end<begin || end>n || (end&3u) || (param && param!=end)) return -1;
    if(param) {
        if(n-param<64 || u32(src+param)!=UINT32_C(0x4c313343)) return -1;
        const unsigned head=u32(src+param+48), m=u32(src+param+12);
        if(head>1024 || m>n-param || 16u*head+16u>n-param-m ||
           u32(src+param+m+16u*head)!=tied) return -1;
    }
    memcpy(out,src,begin);
    struct parser p={base,span,dest,dest+bytes,param?tied:0,src,out,begin,begin,end};
    if(scan(&p)) return -1;
    p32(out+1028,(uint32_t)p.to);
    if(param) {
        if(n-end>C36_NPC_BYTES-p.to) return -1;
        p32(out+1032,(uint32_t)p.to);
        memcpy(out+p.to,src+end,n-end);
        p.to+=n-end;
    }
    *written=p.to;
    return 0;
}
