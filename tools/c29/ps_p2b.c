/* Standalone P2B PS relay for a C29PS1 M=1 firmware image.
 * The model/pool are preloaded and cache maintenance is supplied by
 * a reserved uncached DDR mapping. This program does not deploy them. */
#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#include "ps_relay.h"
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define DDR_PHYS UINT64_C(0x800000000)
#define MAX_DDR UINT64_C(1449551462)
#define PS_MAGIC UINT32_C(0x31535043) /* raw little endian CPS1 */
enum { MARKER=0x45c, PATCH=0x460, TCM=16384, VC=2048 };

static void fail(const char *s)
{
    fprintf(stderr,"%s\n",s);
    exit(1);
}
static void fence_io(void)
{
#if defined(__aarch64__)
    __asm__ volatile("dsb sy" ::: "memory");
#else
    __sync_synchronize();
#endif
}
static uint64_t parse(const char *s)
{
    char *end;
    errno=0;
    uint64_t n=strtoull(s,&end,0);
    if (*s=='-' || errno || end==s || *end) fail("bad numeric argument");
    return n;
}
static uint64_t usec(void)
{
    struct timespec n;
    if (clock_gettime(CLOCK_MONOTONIC,&n)) fail("clock failure");
    return (uint64_t)n.tv_sec*1000000+(uint64_t)n.tv_nsec/1000;
}
static void *map(const char *p,uint64_t offs,size_t len,int write)
{
    struct stat st;
    long page=sysconf(_SC_PAGESIZE);
    int fd=open(p,(write ? O_RDWR:O_RDONLY)|O_SYNC);
    void *o;
    if (fd<0 || fstat(fd,&st) || !S_ISCHR(st.st_mode) || page<=0 ||
        offs>INT64_MAX-len || offs%(uint64_t)page) fail("invalid explicit device mapping");
    o=mmap(NULL,len,PROT_READ|(write ? PROT_WRITE:0),MAP_SHARED,fd,(off_t)offs);
    close(fd);
    if (o==MAP_FAILED) fail("device map failed");
    return o;
}
static size_t input(const char *path,uint8_t *buf,size_t cap)
{
    FILE *f=fopen(path,"rb");
    if (!f) fail("image open failed");
    size_t n=fread(buf,1,cap,f);
    if (fgetc(f)!=EOF || ferror(f) || fclose(f) || !n || (n&3)) fail("invalid image");
    return n;
}
static uint32_t u32(const uint8_t *p)
{
    return (uint32_t)p[0]|(uint32_t)p[1]<<8|(uint32_t)p[2]<<16|(uint32_t)p[3]<<24;
}
static void upload(volatile uint32_t *p,const uint8_t *img,size_t bytes)
{
    for (size_t i=0;i<bytes;i+=4) p[i/4]=u32(img+i);
}
static uint64_t cycles(volatile uint32_t *r)
{
    uint32_t a,b,lo;
    do { a=r[9];lo=r[8];b=r[9]; } while (a!=b);
    return ((uint64_t)a<<32)|lo;
}

int main(int argc,char **argv)
{
    static uint8_t npc[TCM],vc[VC];
    uint64_t mmoff,ddoff,frame,pool,steps,in[2],len,base_offset;
    volatile uint32_t *r;
    volatile const uint32_t *candidates;
    c29_visible vis={0,0,0,0,0};
    struct timespec poll={0,50000};
    uint32_t next=0;
    if(argc==2 && !strcmp(argv[1],"--version")) { puts("C29PS1 M1 P2B ABI 20001"); return 0; }
    if(argc!=12) {
        fputs("ps_p2b MMIO MMIO_OFF DDR DDR_OFF POOL_BYTES NPC_C29PS1 VC FRAME_OFFSET SEED0 SEED1 GEN_COUNT\n",stderr);
        return 2;
    }
    mmoff=parse(argv[2]);ddoff=parse(argv[4]);pool=parse(argv[5]);frame=parse(argv[8]);
    in[0]=parse(argv[9]);in[1]=parse(argv[10]);steps=parse(argv[11]);
    if (pool>MAX_DDR || pool<C29_CANDIDATE_BYTES || frame&63 ||
        frame>pool-C29_CANDIDATE_BYTES || in[0]>=C29_VOCAB || in[1]>=C29_VOCAB ||
        !steps || steps>2046 || ddoff>UINT64_MAX-frame) fail("bad parameters");
    size_t n=input(argv[6],npc,sizeof(npc)),v=input(argv[7],vc,sizeof(vc));
    if (n<1152 || u32(npc+MARKER)!=PS_MAGIC) fail("the firmware does not advertise the specific C29PS1 patch ABI");
    len=(uint64_t)sysconf(_SC_PAGESIZE);
    if (!len || len>65536 || (len&(len-1))) fail("system page size");
    base_offset=(ddoff+frame)&~(len-1);
    len=(ddoff+frame)-base_offset;
    r=map(argv[1],mmoff,65536,1);
    if (r[0]!=UINT32_C(0x5a313547) || r[1]!=UINT32_C(0x00020001) ||
        (r[2]&63)!=63 || r[16]!=UINT32_C(0x02020810) || (r[3]&1)) fail("wrong P2B ABI or busy");
    candidates=map(argv[3],base_offset,(size_t)len+C29_CANDIDATE_BYTES,0);
    candidates+=len/4;
    r[4]=4;r[5]=2;r[6]=0;
    for (unsigned i=0;i<8;i++) r[(0x110+20*i)/4]=0;
    r[0x100/4]=(uint32_t)DDR_PHYS;r[0x104/4]=(uint32_t)(DDR_PHYS>>32);
    r[0x108/4]=(uint32_t)(DDR_PHYS+pool);r[0x10c/4]=(uint32_t)((DDR_PHYS+pool)>>32);r[0x110/4]=1;
    upload(r+0x1000/4,npc,n);
    upload(r+0x5000/4,vc,v);
    vis.epoch=r[0x28/4];
    for (uint32_t i=0;i<steps+2;i++) {
        uint8_t results[C29_CANDIDATE_BYTES];
        uint32_t token=i<2 ? (uint32_t)in[i]:next, score, status, epoch=r[0x28/4]+1;
        uint64_t start=usec(),merge;
        c29_relay tx;
        if (r[3]&1 || c29_begin(&tx,&vis,epoch,1,1)) fail("invalid or stale launch");
        r[(0x1000+PATCH)/4+0]=token;
        r[(0x1000+PATCH)/4+1]=1;
        r[(0x1000+PATCH)/4+2]=vis.kv_tail;
        r[(0x1000+PATCH)/4+3]=vis.draft_tail;
        r[(0x1000+PATCH)/4+4]=vis.dn_page;
        r[(0x1000+PATCH)/4+5]=vis.conv_page;
        r[(0x1000+PATCH)/4+6]=epoch;
        r[(0x1000+PATCH)/4+7]=(uint32_t)frame;
        r[4]=4;fence_io();r[4]=1;fence_io();
        for (;;) {
            status=r[3];
            if (status&20) fail("P2B fault or writeback failure");
            if ((status&11)==10 && r[0x28/4]==epoch) break;
            if (usec()-start>=UINT64_C(120000000)) fail("missing matching IRQ after DDR retirement");
            nanosleep(&poll,NULL);
        }
        fence_io();merge=usec();
        for (unsigned j=0;j<C29_CANDIDATE_BYTES/4;j++) {
            uint32_t val=candidates[j];
            for(unsigned b=0;b<4;b++) results[4*j+b]=(uint8_t)(val>>(8*b));
        }
        if (c29_top1(results,&next,&score) || c29_retire(&tx,epoch,1,1) ||
            c29_irq(&tx,epoch,1) || c29_publish(&tx,1,0,&vis)) fail("invalid candidate or atomic publication");
        r[4]=4;
        printf("{\"epoch\":%" PRIu32 ",\"input\":%" PRIu32 ",\"next\":%" PRIu32
               ",\"cycles\":%" PRIu64 ",\"merge_us\":%" PRIu64 ",\"wall_us\":%" PRIu64 "}\n",
               epoch,token,next,cycles(r),usec()-merge,usec()-start);
        fflush(stdout);
    }
    return 0;
}
