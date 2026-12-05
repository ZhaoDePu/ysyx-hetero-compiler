/* Execute the linked RV32E image with a register-accurate VQ transport sink.
 * The sink validates real descriptors and mailboxes. Engine arithmetic is
 * independently covered by frozen RTL, not by this instruction-level probe.
 */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int (*layer_fn)(void *,uint32_t,uint32_t *);

enum { TCM=16384, IO=0x10000000, SRAM_BEGIN=0x4000, SRAM_LIMIT=0x200000 };
struct load_span { uint32_t at; uint64_t bytes; };
struct cpu {
    uint8_t code[TCM];
    uint32_t pc,reg[16],io[40],caps,seq,ack,mail,neg,starts;
    uint64_t base,span,clocks,queues[7],fences,quant_batches,read,write;
    layer_fn layer;
    void *opaque;
    uint32_t next_layer;
    unsigned held_tc, pending_tc;
    struct load_span recent[2][2];
#ifndef C37_LIBRARY
    uint64_t *pc_count;
    uint64_t stage_instructions[25];
#endif
};

static uint32_t word(const uint8_t *p)
{
    return (uint32_t)p[0]|(uint32_t)p[1]<<8|(uint32_t)p[2]<<16|(uint32_t)p[3]<<24;
}

static uint32_t bits(const uint32_t *d,unsigned bit,unsigned n)
{
    uint64_t w=(uint64_t)d[bit/32]>>(bit%32);
    if(n+bit%32>32) w|=(uint64_t)d[bit/32+1]<<(32-bit%32);
    return (uint32_t)(w&((UINT64_C(1)<<n)-1));
}

static int in_sram(uint32_t at,uint64_t bytes)
{
    return !(at&63u) && at>=SRAM_BEGIN && at<SRAM_LIMIT && bytes<=SRAM_LIMIT-at;
}

static uint64_t rect(uint32_t rows,uint32_t step,uint32_t len)
{
    return (uint64_t)(rows-1)*step+len;
}

static int disjoint(uint32_t a,uint64_t an,uint32_t b,uint64_t bn)
{
    return a>=b+bn || b>=a+an;
}

static int retire(struct cpu *c)
{
    const uint32_t control=c->io[24],q=control&7u,*d=c->io+16;
    if(q>4 || c->io[29] || c->io[30]) return -1;
    if(control!=q) {
        /* Two relative dependencies on LD0 and LD1. Each must land in the
         * queue's two-deep prefetch history and cover the TC operand. */
        if(q!=3 || control!=UINT32_C(0x100db)) return -1;
        for(unsigned port=0;port<2;++port) {
            const unsigned delta=c->io[27+port];
            if(!delta || delta>2 || delta>c->queues[port]) return -1;
            const struct load_span *rise=&c->recent[port][(c->queues[port]-delta)&1];
            const uint32_t at=bits(d,port?0:44,22);
            const uint64_t groups=1u+bits(d,163,10);
            const uint64_t needed=port?groups*192-64:groups*1152-128;
            if(at<rise->at || (uint64_t)(at-rise->at)+needed>rise->bytes) return -1;
        }
    }
    if(q<3) {
        const uint64_t at=((uint64_t)bits(d,32,16)<<32)|d[0];
        const uint64_t ext=at+bits(d,48,32);
        const unsigned bytes=64*(1+bits(d,102,12)), rows=1+bits(d,114,12), planes=1+bits(d,126,12);
        const uint64_t external=rect(rows,bits(d,138,24),bytes)+rect(planes,bits(d,162,24),0);
        const uint64_t local=rect(rows,bits(d,186,22),bytes)+rect(planes,bits(d,208,22),0);
        if((ext&63u) || ext<c->base || ext-c->base>c->span || external>c->span-(ext-c->base)
           || !in_sram(bits(d,80,22),local) || (d[7]&0xffffffc0u)) return -1;
        if(q<2) c->recent[q][c->queues[q]&1]=(struct load_span){bits(d,80,22),local};
        uint64_t *n=q==2 ? &c->write:&c->read;
        *n+=(uint64_t)bytes*rows*planes;
    } else if(q==3) {
        for(unsigned i=0;i<5;++i) if(!in_sram(bits(d,22*i,22),64)) return -1;
    } else if(bits(d,66,1)) {
        const unsigned a=bits(d,0,22), b=bits(d,22,22), sc=bits(d,44,22);
        const unsigned groups=bits(d,68,8)+1, i=bits(d,76,12), j=bits(d,88,12), k=bits(d,100,12);
        const unsigned write_scale=bits(d,67,1);
        const uint64_t an=rect(groups,64*i,256),bn=rect(groups,64*j,512),sn=rect(groups,64*k,64);
        if((groups>1 && ((i && i<4) || j<8 || (write_scale && !k))) ||
           (!write_scale && (sc || k)) || (d[3]&0xffff0000u) || d[4] || d[5] || d[6] || d[7] ||
           !in_sram(a,an) || !in_sram(b,bn) || !disjoint(a,an,b,bn) ||
           (write_scale && (!in_sram(sc,sn) || !disjoint(a,an,sc,sn) || !disjoint(b,bn,sc,sn))))
            return -1;
        ++c->quant_batches;
        if(bits(d,64,1)) ++c->neg;
    } else if(!in_sram(bits(d,34,22),64) || (bits(d,65,1)&&!bits(d,64,1))) {
        return -1;
    }
    if(c->layer) {
        const uint32_t ordinal=c->reg[15];
        if(ordinal>24 || (ordinal<c->next_layer && c->next_layer!=25)) return -1;
        while(c->next_layer<ordinal) {
            if(c->layer(c->opaque,c->next_layer,NULL)) return -1;
            ++c->next_layer;
        }
    }
    if(q==3 || (q==4 && !bits(d,66,1) && bits(d,64,1))) {
        if(c->ack!=c->seq) {
            if(q!=3 || !c->held_tc || c->pending_tc || control!=UINT32_C(0x100db)) return -1;
            c->pending_tc=1;
            ++c->queues[q];
            return 0;
        }
        ++c->seq;
        c->held_tc=q==3;
        c->mail=0;
        if(q==4 && !bits(d,65,1)) {
            if(c->layer) {
                if(c->next_layer!=24 || c->reg[15]!=24 || c->layer(c->opaque,24,&c->mail) ||
                   c->mail>=248320) return -1;
                ++c->next_layer;
            } else c->mail=198;
        }
    }
    ++c->queues[q];
    return 0;
}

static int load(struct cpu *c,uint32_t at,uint32_t *x)
{
    if(at&3u) return -1;
    if(at<TCM) {*x=word(c->code+at); return 0;}
    if(at<IO || at>=IO+160) return -1;
    switch((at-IO)/4) {
    case 4: *x=c->caps; return 0;
    case 33: if(c->io[31]&96u) return -1; ++c->fences; *x=0; return 0;
    case 34: *x=c->ack!=c->seq; return 0;
    case 35: *x=c->mail; return 0;
    case 36: *x=2; return 0;
    case 37: *x=c->seq; return 0;
    default: return -1;
    }
}

static int store(struct cpu *c,uint32_t at,uint32_t x)
{
    if(at<IO+64 || at>=IO+160 || at&3u) return -1;
    unsigned r=(at-IO)/4;
    c->io[r]=x;
    if(r==25) return retire(c);
    if(r==39) {
        if(c->io[38]!=2 || x!=c->seq || c->ack+1!=x) return -1;
        c->ack=x;
        c->held_tc=c->pending_tc;
        if(c->pending_tc) {
            c->pending_tc=0;
            ++c->seq;
            c->mail=0;
        }
    }
    return 0;
}

static int32_t sign(uint32_t bits,unsigned n)
{
    return (int32_t)((bits^(1u<<(n-1)))-(1u<<(n-1)));
}

static int step(struct cpu *c)
{
    uint32_t w=0;
    if(c->pc>=TCM || load(c,c->pc,&w)) return -1;
#ifndef C37_LIBRARY
    if(c->pc_count) {
        if(c->reg[15]>=25) return -1;
        ++c->pc_count[c->pc/4];
        ++c->stage_instructions[c->reg[15]];
    }
#endif
    const unsigned o=w&127u, r=(w>>7)&31u, f=(w>>12)&7u, a=(w>>15)&31u, b=(w>>20)&31u;
    const uint32_t A=c->reg[a&15],B=c->reg[b&15];
    const int32_t delta=sign(w>>20,12);
    uint32_t dst=0, pc=c->pc+4;
    int save=1;
    switch(o) {
    case 0x03:
        if(f==4 && a==3 && A+delta<TCM) dst=c->code[A+delta];
        else if(f!=2 || load(c,A+delta,&dst)) return -1;
        break;
    case 0x13:
        switch(f) {
        case 0: dst=A+delta; break;
        case 1: dst=A<<(b&31); break;
        case 3: dst=A<(uint32_t)delta; break;
        case 4: dst=A^(uint32_t)delta; break;
        case 5: dst=A>>(b&31); break;
        case 6: dst=A|(uint32_t)delta; break;
        case 7: dst=A&(uint32_t)delta; break;
        default: return -1;
        }
        break;
    case 0x23:
        if(f!=2 || store(c,A+sign((w>>25)<<5|r,12),B)) return -1;
        save=0; break;
    case 0x33:
        switch(f) {
        case 0: dst=(w>>30)&1 ? A-B:A+B; break;
        case 1: dst=A<<(B&31); break;
        case 4: dst=A^B; break;
        case 5: dst=A>>(B&31); break;
        case 6: dst=A|B; break;
        case 7: dst=A&B; break;
        default: return -1;
        }
        break;
    case 0x37: dst=w&0xfffff000u; break;
    case 0x63: {
        const int take=f==0?A==B:f==1?A!=B:f==6?A<B:f==7?A>=B:-1;
        if(take<0) return -1;
        if(take) pc=c->pc+sign(((w>>31)<<12)|((r&1)<<11)|((w>>25&63u)<<5)|(r&30u),13);
        save=0;
        break;
    }
    case 0x67: if(f!=0) return -1; dst=pc; pc=(A+delta)&~1u; break;
    case 0x6f: dst=pc;
        pc=c->pc+sign((w>>31)<<20 | (w&0xff000u) | ((w>>20&1u)<<11) | ((w>>21&1023u)<<1),21);
        break;
    case 0x73: return w==0x00100073u ? 1:-1;
    default: return -1;
    }
    if(save && r) {
        if(r>=16) return -1;
        c->reg[r]=dst;
    }
    c->pc=pc;
    return 0;
}

int c37_execute(const uint8_t *image,size_t bytes,uint64_t base,uint64_t span,
                uint32_t caps,layer_fn layer,void *opaque,uint64_t *instructions)
{
    if(!image || !bytes || bytes>TCM || bytes%4 || !layer || !instructions) return -1;
    struct cpu c={0};
    memcpy(c.code,image,bytes);
    c.base=base; c.span=span; c.caps=caps;
    c.layer=layer; c.opaque=opaque; c.starts=1;
    while(c.clocks++<100000000) {
        int rc=step(&c);
        if(!rc) continue;
        *instructions=c.clocks;
        if(rc==1 && c.next_layer==25 && c.ack==c.seq) return 0;
        break;
    }
    return -1;
}

#ifndef C37_LIBRARY
int main(int argc,char **argv)
{
    if(argc<4 || argc>5) return 2;
    FILE *f=fopen(argv[1],"rb");
    if(!f) return 2;
    struct cpu c={0};
    const size_t n=fread(c.code,1,sizeof(c.code),f);
    const int invalid=fgetc(f)!=EOF || ferror(f);
    if(fclose(f) || invalid || !n || n%4) return 2;
    c.base=strtoull(argv[2],NULL,0);
    c.span=strtoull(argv[3],NULL,0);
    c.caps=argc==5?(uint32_t)strtoul(argv[4],NULL,0):0x3efu;
    c.starts=1;
    uint64_t profile[TCM/4]={0};
    if(getenv("C38_ISA_PROFILE")) c.pc_count=profile;
    while(c.clocks++<100000000) {
        const int rc=step(&c);
        if(rc==1 && c.ack==c.seq && c.fences && c.queues[3] && c.quant_batches) {
            printf("{\"case\":\"descriptor transport only\",\"starts\":%u,\"instructions\":%" PRIu64
                   ",\"ld0\":%" PRIu64 ",\"ld1\":%" PRIu64 ",\"st\":%" PRIu64 ",\"tc\":%" PRIu64
                   ",\"vc\":%" PRIu64 ",\"quant\":%" PRIu64 ",\"quant_scale_bit64\":%" PRIu64
                   ",\"read_bytes\":%" PRIu64 ",\"write_bytes\":%" PRIu64 ",\"mailbox_acks\":%u}\n",
                   c.starts,c.clocks,c.queues[0],c.queues[1],c.queues[2],c.queues[3],c.queues[4],
                   c.quant_batches,(uint64_t)c.neg,c.read,c.write,c.ack);
            if(c.pc_count) {
                printf("{\"event\":\"instruction_profile\",\"stage\":[");
                for(unsigned i=0;i<25;++i) printf("%s%" PRIu64,i?",":"",c.stage_instructions[i]);
                printf("],\"pc\":[");
                int sep=0;
                for(unsigned i=0;i<TCM/4;++i) if(profile[i]) {
                    printf("%s[%u,%" PRIu64 "]",sep?",":"",i*4,profile[i]);
                    sep=1;
                }
                puts("]}");
            }
            return 0;
        }
        if(rc) break;
    }
    fprintf(stderr,"RV32E fault or timeout at 0x%08" PRIx32 " after %" PRIu64 " instructions\n",c.pc,c.clocks);
    return 1;
}
#endif
