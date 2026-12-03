/* P2B ABI 0x00020001. Use only the reserved, uncached Gen2 DDR aperture. */
#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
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

enum { MMIO=65536, DDR=262144, NPC=16384, VC=2048 };
#define BASE UINT64_C(0x800000000)

static void fail(const char *what)
{
    fprintf(stderr, "%s\n", what);
    exit(1);
}

static void sync_io(void)
{
#if defined(__aarch64__) || defined(__arm__)
    __asm__ volatile ("dsb sy" ::: "memory");
#else
    __sync_synchronize();
#endif
}

static uint64_t number(const char *s)
{
    char *end;
    unsigned long long v;
    errno=0;
    if (*s=='-') fail("negative offset");
    v=strtoull(s,&end,0);
    if (errno || end==s || *end) fail("bad numeric argument");
    return (uint64_t)v;
}

static void *device(const char *name, uint64_t offset, size_t length)
{
    struct stat st;
    long page=sysconf(_SC_PAGESIZE);
    int fd=open(name,O_RDWR|O_SYNC);
    void *result;
    if (fd<0 || fstat(fd,&st) || !S_ISCHR(st.st_mode))
        fail("device must be an accessible character mapping");
    if (page<=0 || offset%(uint64_t)page || offset>INT64_MAX-length)
        fail("bad device map offset");
    result=mmap(NULL,length,PROT_READ|PROT_WRITE,MAP_SHARED,fd,(off_t)offset);
    close(fd);
    if (result==MAP_FAILED) fail("mmap failed");
    return result;
}

static size_t load(const char *name, unsigned char *p, size_t maximum)
{
    FILE *f=fopen(name,"rb");
    size_t n;
    if (!f) fail("input open failed");
    n=fread(p,1,maximum,f);
    if (ferror(f) || fgetc(f)!=EOF || fclose(f)) fail("input size or read failed");
    return n;
}

static void upload(volatile uint32_t *mmio, unsigned offset, const unsigned char *p, size_t n)
{
    size_t i;
    if (!n || (n&3)) fail("instruction window requires whole words");
    for (i=0;i<n;i+=4)
        mmio[offset/4+i]=(uint32_t)p[i]|((uint32_t)p[i+1]<<8)|
                         ((uint32_t)p[i+2]<<16)|((uint32_t)p[i+3]<<24);
}

static uint64_t monotonic(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC,&ts)) fail("clock_gettime failed");
    return (uint64_t)ts.tv_sec*1000+(uint64_t)ts.tv_nsec/1000000;
}

static uint64_t cycle_count(volatile const uint32_t *reg)
{
    uint32_t hi,lo,again;
    do {
        hi=reg[0x24/4];
        lo=reg[0x20/4];
        again=reg[0x24/4];
    } while (hi!=again);
    return ((uint64_t)hi<<32)|lo;
}

int main(int argc, char **argv)
{
    volatile uint32_t *reg;
    unsigned char *window;
    static unsigned char input[DDR],npc[NPC],vc[VC];
    size_t npc_n,vc_n;
    uint64_t deadline,cycles,mode,limit=BASE+DDR;
    uint32_t status;
    unsigned i;
    FILE *dump;
    struct timespec delay={0,1000000};
    if (argc!=10) {
        fprintf(stderr,"board_loader MMIO_DEV MMIO_OFFSET DDR_DEV DDR_OFFSET INIT NPC VC DUMP SERIAL\n");
        return 2;
    }
    mode=number(argv[9]);
    if (mode>1) fail("Serialize must be 0 or 1");
    if (load(argv[5],input,DDR)!=DDR) fail("expected 256 KiB initial DDR");
    npc_n=load(argv[6],npc,NPC); vc_n=load(argv[7],vc,VC);
    if (!npc_n || !vc_n || (npc_n&3) || (vc_n&3)) fail("invalid firmware size");
    reg=device(argv[1],number(argv[2]),MMIO);
    if (reg[0]!=UINT32_C(0x5a313547) || reg[1]!=UINT32_C(0x00020001) ||
        (reg[2]&UINT32_C(0x3f))!=UINT32_C(0x3f) || reg[0x40/4]!=UINT32_C(0x02020810))
        fail("P2B ABI identity mismatch");
    if (reg[3]&1) fail("Tile busy");
    window=device(argv[3],number(argv[4]),DDR);
    memcpy(window,input,DDR);
    sync_io();
    reg[0x10/4]=4;
    reg[0x14/4]=(uint32_t)mode|2u;
    reg[0x18/4]=0;
    for (i=0;i<8;++i) reg[(0x110+20*i)/4]=0;
    reg[0x100/4]=(uint32_t)BASE;
    reg[0x104/4]=(uint32_t)(BASE>>32);
    reg[0x108/4]=(uint32_t)limit;
    reg[0x10c/4]=(uint32_t)(limit>>32);
    reg[0x110/4]=1;
    upload(reg,0x1000,npc,npc_n);
    upload(reg,0x5000,vc,vc_n);
    sync_io();
    reg[0x10/4]=1;
    sync_io();
    deadline=monotonic()+120000;
    for (;;) {
        status=reg[3];
        if (status&(4u|16u)) fail("P2B fault or watchdog");
        if ((status&0xbu)==0xau) break;
        if (monotonic()>=deadline) fail("P2B IRQ timeout");
        nanosleep(&delay,NULL);
    }
    sync_io();
    cycles=cycle_count(reg);
    dump=fopen(argv[8],"wb");
    if (!dump || fwrite(window,1,DDR,dump)!=DDR || fclose(dump)) fail("DDR result dump failed");
    reg[0x10/4]=4;
    sync_io();
    printf("{\"epoch\":%" PRIu32 ",\"cycles\":%" PRIu64 ",\"status\":%" PRIu32 "}\n",
           reg[0x28/4],cycles,status);
    munmap(window,DDR);
    munmap((void *)reg,MMIO);
    return 0;
}
