/* Board entry point. All device access follows an explicit --case or --ps. */
#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#include "loader_core.h"
#include "ps_relay.h"
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { MMIO_N=65536, NPC_N=16384, VC_N=2048, SC_N=2048, SRAM_N=2097152 };
enum { ID=0, ABI=1, CAPS=2, STATUS=3, START=4, CONTROL=5, WATCHDOG=6,
       CYCLES_LO=8, CYCLES_HI=9, EPOCH=10, SRAM_ADDR=12, SRAM_PUT=13,
       GEOM=16, SRAM_BUFFER=0x200/4, NPC=0x1000/4, VC=0x5000/4, SC=0x6000/4,
       PS_MARKER=0x45c, PS_PATCH=0x460/4 };
#define PS_MAGIC UINT32_C(0x31535043)

struct device_map { void *addr; size_t bytes; int fd; };
struct control { struct device_map mmio; volatile uint32_t *r; enum c30_profile type; };
struct completed { uint32_t epoch,status; uint64_t cycles,wall_us; };

static void fail(const char *what)
{
    fprintf(stderr,"%s\n",what);
    exit(1);
}

static uint64_t number(const char *input)
{
    char *end;
    uint64_t n;
    if (input[0]<'0' || input[0]>'9') fail("invalid number");
    errno=0;
    n=strtoull(input,&end,0);
    if (errno || end==input || *end) fail("invalid number");
    return n;
}

static uint32_t word(const char *s)
{
    uint64_t x=number(s);
    if (x>UINT32_MAX) fail("32-bit value required");
    return (uint32_t)x;
}

static uint32_t clock_hz(const char *s)
{
    uint32_t hz;
    if (c30_clock_hz(s,&hz)) fail("clock must be 145, 149.976, 150, 166.665 or 200 MHz");
    return hz;
}

static enum c30_profile profile(const char *s)
{
    if (!strcmp(s,"auto")) return C30_AUTO;
    if (!strcmp(s,"p2b")) return C30_P2B;
    if (!strcmp(s,"p2c")) return C30_P2C;
    fail("profile must be auto, p2b or p2c");
    return C30_AUTO;
}

static const char *name(enum c30_profile mode)
{
    return mode==C30_P2C ? "p2c" : "p2b";
}

static uint64_t usec(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC,&ts)) fail("CLOCK_MONOTONIC failed");
    return (uint64_t)ts.tv_sec*1000000u+(uint64_t)ts.tv_nsec/1000u;
}

static void barrier(void)
{
#if defined(__aarch64__)
    __asm__ volatile("dsb sy" ::: "memory");
#else
    __sync_synchronize();
#endif
}

static size_t page_size(void)
{
    long n=sysconf(_SC_PAGESIZE);
    if (n<=0) fail("bad page size");
    return (size_t)n;
}

static struct device_map device(const char *path,uint64_t offset,size_t bytes,
                                int writeable,int exclusive)
{
    struct stat st;
    struct device_map m;
    if (!bytes || offset%page_size() || (uint64_t)bytes>(uint64_t)INT64_MAX ||
        offset>(uint64_t)INT64_MAX-bytes) fail("bad map offset or size");
    m.fd=open(path,(writeable?O_RDWR:O_RDONLY)|O_SYNC);
    if (m.fd<0 || fstat(m.fd,&st) || !S_ISCHR(st.st_mode)) fail("expected a character device");
    if (exclusive && flock(m.fd,LOCK_EX|LOCK_NB)) fail("MMIO device is owned by another process");
    m.bytes=bytes;
    m.addr=mmap(NULL,bytes,PROT_READ|(writeable?PROT_WRITE:0),MAP_SHARED,m.fd,(off_t)offset);
    if (m.addr==MAP_FAILED) fail("device mmap failed");
    return m;
}

static void unmap(struct device_map m)
{
    munmap(m.addr,m.bytes);
    close(m.fd);
}

static uint32_t get_le(const uint8_t *p)
{
    return (uint32_t)p[0]|(uint32_t)p[1]<<8|(uint32_t)p[2]<<16|(uint32_t)p[3]<<24;
}

static size_t load(const char *path,uint8_t *ptr,size_t limit)
{
    FILE *f=fopen(path,"rb");
    if (!f) fail("input open failed");
    const size_t bytes=fread(ptr,1,limit,f);
    int bad=fgetc(f)!=EOF || ferror(f);
    if (fclose(f) || bad) fail("input error or too large");
    return bytes;
}

static void upload(volatile uint32_t *window,const uint8_t *ptr,size_t bytes)
{
    for (size_t off=0;off<bytes;off+=4) window[off/4]=get_le(ptr+off);
}

static struct control control(const char *dev,uint64_t offset,enum c30_profile need)
{
    struct control c;
    c.mmio=device(dev,offset,MMIO_N,1,1);
    c.r=c.mmio.addr;
    if (c30_identify(c.r[ID],c.r[ABI],c.r[CAPS],c.r[GEOM],need,&c.type))
        fail("Tile identity mismatch (MAGIC/ABI/CAP/GEOM)");
    if (c.r[STATUS]&1u) fail("Tile busy");
    return c;
}

static void mpu(volatile uint32_t *r,uint64_t bytes)
{
    uint64_t end;
    if (c30_window_limit(C30_DDR_BASE,bytes,&end)) fail("invalid high-DDR pool");
    for (unsigned i=0;i<8;i++) r[(0x110u+20u*i)/4]=0;
    r[0x100/4]=(uint32_t)C30_DDR_BASE;
    r[0x104/4]=(uint32_t)(C30_DDR_BASE>>32);
    r[0x108/4]=(uint32_t)end;
    r[0x10c/4]=(uint32_t)(end>>32);
    r[0x110/4]=1;
}

/* The optional file contains aligned address/u32le followed by 64 data bytes. */
static void sram_preload(volatile uint32_t *r,const char *path)
{
    if (!strcmp(path,"-")) return;
    uint8_t rec[68];
    FILE *f=fopen(path,"rb");
    if (!f) fail("SRAM preload open failed");
    for (unsigned n=0;;n++) {
        size_t got=fread(rec,1,sizeof(rec),f);
        if (got==0 && feof(f)) break;
        if (got!=sizeof(rec) || n>=SRAM_N/64) fail("invalid SRAM preload record");
        uint32_t addr=get_le(rec);
        if ((addr&63u) || addr>=SRAM_N) fail("SRAM preload out of range");
        r[SRAM_ADDR]=addr;
        upload(r+SRAM_BUFFER,rec+4,64);
        barrier();
        r[SRAM_PUT]=1;
        barrier();
    }
    fclose(f);
}

static uint64_t cycles(volatile const uint32_t *r)
{
    uint32_t a,b,low;
    do { a=r[CYCLES_HI]; low=r[CYCLES_LO]; b=r[CYCLES_HI]; } while (a!=b);
    return (uint64_t)a<<32|low;
}

static struct completed launch(volatile uint32_t *r,uint32_t previous)
{
    struct completed c;
    const struct timespec sleep={0,50000L};
    uint64_t started=usec();
    if (previous==UINT32_MAX || r[EPOCH]!=previous || r[STATUS]&1u)
        fail("busy, stale or exhausted Tile epoch");
    r[START]=4;
    barrier();
    r[START]=1;
    barrier();
    for (;;) {
        uint32_t first=r[EPOCH],status=r[STATUS],second=r[EPOCH];
        if (first==second) {
            int check=c30_completion(previous+1,first,status);
            if (check<0) fail("Tile fault, timeout or unexpected epoch");
            if (check==1) {
                barrier();
                c.epoch=first;
                c.status=status;
                c.cycles=cycles(r);
                c.wall_us=usec()-started;
                if (!c.cycles || r[EPOCH]!=first) fail("counter or epoch changed at completion");
                return c;
            }
        }
        if (usec()-started>=UINT64_C(120000000)) fail("no matching post-writeback IRQ");
        nanosleep(&sleep,NULL);
    }
}

static void save(const char *path,const void *ptr,size_t bytes)
{
    int fd=open(path,O_WRONLY|O_CREAT|O_EXCL,0644);
    FILE *f;
    if (fd<0 || !(f=fdopen(fd,"wb"))) fail("DDR dump must be a new file");
    size_t n=fwrite(ptr,1,bytes,f);
    if (fclose(f) || n!=bytes) fail("DDR dump failed");
}

static void print_rates(uint32_t hz,uint64_t count,uint64_t tokens,uint64_t r,uint64_t w,
                        int traffic_known)
{
    struct c30_metrics p;
    if (c30_measure(hz,count,tokens,r,w,&p)) fail("invalid measurement");
    printf("\"clock_hz\":%" PRIu32 ",\"cycles\":%" PRIu64 ",\"milliseconds\":%.9f,"
           "\"pl_tokens_per_second\":%.9f",hz,count,p.milliseconds,p.tokens_per_second);
    if (traffic_known) printf(",\"read_gbps\":%.9f,\"write_gbps\":%.9f",p.read_gbps,p.write_gbps);
}

static void load_firmware(volatile uint32_t *r,const uint8_t *npc,size_t n,
                          const uint8_t *vc,size_t v)
{
    upload(r+NPC,npc,n);
    upload(r+VC,vc,v);
    barrier();
}

static void run_case(char **arg,const char *sc_path)
{
    static uint8_t npc[NPC_N],vc[VC_N],sc[SC_N];
    uint32_t hz=clock_hz(arg[3]),serial=word(arg[14]);
    uint64_t bytes=number(arg[8]),last;
    uint64_t read=number(arg[15]),write=number(arg[16]);
    if (serial>1 || bytes>64u*1024u*1024u || c30_window_limit(C30_DDR_BASE,bytes,&last))
        fail("invalid case aperture or serialize mode");
    const size_t n=load(arg[10],npc,sizeof(npc)),v=load(arg[11],vc,sizeof(vc));
    if (!n || !v || ((n|v)&3u)) fail("expected whole firmware words");
    const size_t sn=sc_path ? load(sc_path,sc,sizeof(sc)) : 0;
    if (sc_path && (!sn || (sn&3u) || profile(arg[2])!=C30_P2C))
        fail("SC job requires whole-word microcode and explicit P2C profile");
    struct control c=control(arg[4],number(arg[5]),profile(arg[2]));
    struct device_map ddr=device(arg[6],number(arg[7]),(size_t)bytes,1,0);
    memset(ddr.addr,0,(size_t)bytes);
    if (strcmp(arg[9],"-")) (void)load(arg[9],ddr.addr,(size_t)bytes);
    barrier();
    c.r[CONTROL]=serial|2u;
    c.r[WATCHDOG]=0;
    mpu(c.r,bytes);
    sram_preload(c.r,arg[12]);
    load_firmware(c.r,npc,n,vc,v);
    if (sn) { upload(c.r+SC,sc,sn); barrier(); }
    struct completed done=launch(c.r,c.r[EPOCH]);
    save(arg[13],ddr.addr,(size_t)bytes);
    c.r[START]=4;
    barrier();
    printf("{\"profile\":\"%s\",\"epoch\":%" PRIu32 ",\"status\":%" PRIu32
           ",\"host_wait_us\":%" PRIu64 ",",name(c.type),done.epoch,done.status,done.wall_us);
    print_rates(hz,done.cycles,0,read,write,1);
    puts("}");
    unmap(ddr);
    unmap(c.mmio);
}

/* Upload a dense packed image to the start of the reserved high-DDR pool.
 * This path never repacks a weight or touches the state beyond image bytes. */
static void stage_weights(char **arg)
{
    struct stat st;
    uint64_t limit,bytes,offset=number(arg[5]),pool=number(arg[6]);
    int fd=open(arg[7],O_RDONLY);
    if (fd<0 || fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size<=0)
        fail("invalid weight image");
    bytes=(uint64_t)st.st_size;
    if (bytes>pool || (bytes&63u) || c30_window_limit(C30_DDR_BASE,pool,&limit))
        fail("weight image exceeds the reserved pool or is not line-aligned");
    struct control c=control(arg[2],number(arg[3]),C30_P2C);
    struct device_map ddr=device(arg[4],offset,(size_t)bytes,1,0);
    for (uint64_t written=0;written<bytes;) {
        const size_t n=bytes-written>1048576u?1048576u:(size_t)(bytes-written);
        ssize_t read_n=read(fd,(uint8_t *)ddr.addr+written,n);
        if (read_n<0 && errno==EINTR) continue;
        if (read_n<=0) fail("weight staging stopped before the complete image");
        written+=(uint64_t)read_n;
    }
    barrier();
    printf("{\"profile\":\"p2c\",\"staged_bytes\":%" PRIu64 "}\n",bytes);
    close(fd);
    unmap(ddr);
    unmap(c.mmio);
}

/* Existing CPS1 firmware patch header. NPC-local mailbox ACKs, when present,
 * remain inside that firmware. Host decisions use the four DDR candidate lines. */
static void run_ps(char **arg)
{
    static uint8_t npc[NPC_N],vc[VC_N];
    uint8_t frame[C29_CANDIDATE_BYTES];
    uint32_t hz=clock_hz(arg[2]),seeds[2]={word(arg[11]),word(arg[12])},steps=word(arg[13]);
    uint64_t ddr_off=number(arg[6]),pool=number(arg[7]),frame_off=number(arg[10]),last;
    if (seeds[0]>=C29_VOCAB || seeds[1]>=C29_VOCAB || !steps || steps>2046 ||
        c30_window_limit(C30_DDR_BASE,pool,&last) || pool<sizeof(frame) ||
        frame_off>pool-sizeof(frame) || (frame_off&63u) || ddr_off%page_size() ||
        ddr_off>UINT64_MAX-frame_off) fail("invalid PS generation configuration");
    const size_t n=load(arg[8],npc,sizeof(npc)),v=load(arg[9],vc,sizeof(vc));
    if (n<1152 || !v || ((n|v)&3u) || get_le(npc+PS_MARKER)!=PS_MAGIC)
        fail("CPS1-marked model firmware and whole VC words are required");
    struct control c=control(arg[3],number(arg[4]),C30_P2C);
    size_t page=page_size();
    uint64_t absolute=ddr_off+frame_off,offset=absolute%page;
    struct device_map ddr=device(arg[5],absolute-offset,(size_t)offset+sizeof(frame),1,0);
    volatile uint32_t *result=(volatile uint32_t *)((uint8_t *)ddr.addr+offset);
    c.r[CONTROL]=2;
    c.r[WATCHDOG]=0;
    mpu(c.r,pool);
    load_firmware(c.r,npc,n,vc,v);
    c29_visible visible={0,0,0,0,0};
    visible.epoch=c.r[EPOCH];
    uint32_t next=0;
    uint64_t generated_cycles=0,greedy_begin=0,greedy_end=0;
    for (uint32_t i=0;i<steps+2u;i++) {
        c29_relay tx;
        if (i==2u) greedy_begin=usec();
        uint32_t input=i<2u ? seeds[i] : next,score=0;
        if (c29_begin(&tx,&visible,visible.epoch+1u,1,1) || c.r[STATUS]&1u)
            fail("busy or stale relay state");
        volatile uint32_t *patch=c.r+NPC+PS_PATCH;
        patch[0]=input;patch[1]=1;patch[2]=visible.kv_tail;patch[3]=visible.draft_tail;
        patch[4]=visible.dn_page;patch[5]=visible.conv_page;patch[6]=tx.epoch;patch[7]=(uint32_t)frame_off;
        for (unsigned j=0;j<sizeof(frame)/4;j++) result[j]=UINT32_MAX;
        barrier();
        struct completed done=launch(c.r,visible.epoch);
        for (unsigned j=0;j<sizeof(frame)/4;j++) {
            uint32_t x=result[j];
            for (unsigned b=0;b<4;b++) frame[4*j+b]=(uint8_t)(x>>(8*b));
        }
        barrier();
        for (unsigned row=0;row<C29_WINDOWS;row++) {
            unsigned count=0;
            for (unsigned b=0;b<64;b++) count+=frame[row*64u+b]==255u;
            if (count==64) fail("post-writeback IRQ left a stale DDR candidate line");
        }
        if (c.r[EPOCH]!=done.epoch || c30_next_token(tx.epoch,done.epoch,done.status,frame,&next,&score) ||
            c29_retire(&tx,done.epoch,1,1) || c29_irq(&tx,done.epoch,1) ||
            c29_publish(&tx,1,0,&visible))
            fail("candidate or state publication rejected");
        c.r[START]=4;
        barrier();
        if (i>=2u) {
            if (UINT64_MAX-generated_cycles<done.cycles) fail("cycle sum overflow");
            generated_cycles+=done.cycles;
            greedy_end=usec();
        }
        printf("{\"profile\":\"p2c\",\"phase\":\"%s\",\"input\":%" PRIu32 ",\"next\":%" PRIu32
               ",\"epoch\":%" PRIu32 ",\"kv_tail\":%" PRIu32 ",\"host_wait_us\":%" PRIu64 ",",
               i<2u?"seed":"greedy",input,next,visible.epoch,visible.kv_tail,done.wall_us);
        print_rates(hz,done.cycles,i<2u?0u:1u,0,0,0);
        puts("}");fflush(stdout);
    }
    const uint64_t wall=greedy_end-greedy_begin;
    printf("{\"generated\":%" PRIu32 ",\"host_wall_us\":%" PRIu64
           ",\"host_tokens_per_second\":%.9f,\"ps_candidate_read_bytes\":%" PRIu64 ",",
           steps,wall,wall?steps*1e6/(double)wall:0.,(uint64_t)steps*sizeof(frame));
    print_rates(hz,generated_cycles,steps,0,0,0);
    puts("}");
    unmap(ddr);
    unmap(c.mmio);
}

int main(int argc,char **arg)
{
    if (argc==2 && !strcmp(arg[1],"--version")) { puts("C30 Loader P2B/P2C ABI 0x00020001"); return 0; }
    if (argc==7 && !strcmp(arg[1],"--identify")) {
        enum c30_profile actual;
        if (c30_identify(word(arg[2]),word(arg[3]),word(arg[4]),word(arg[5]),profile(arg[6]),&actual))
            fail("Tile identity mismatch (MAGIC/ABI/CAP/GEOM)");
        puts(name(actual));
    } else if (argc==7 && !strcmp(arg[1],"--measure")) {
        uint32_t hz=clock_hz(arg[2]);
        uint64_t n=number(arg[3]),tokens=number(arg[4]),read=number(arg[5]),write=number(arg[6]);
        if (!n) fail("number of cycles must be positive");
        putchar('{');
        print_rates(hz,n,tokens,read,write,1);
        puts("}");
    } else if (argc==17 && !strcmp(arg[1],"--case")) run_case(arg,NULL);
    else if (argc==18 && !strcmp(arg[1],"--case-sc")) run_case(arg,arg[17]);
    else if (argc==8 && !strcmp(arg[1],"--stage")) stage_weights(arg);
    else if (argc==14 && !strcmp(arg[1],"--ps")) run_ps(arg);
    else {
        fputs("loader --identify MAGIC ABI CAPS GEOM PROFILE\n"
              "loader --measure MHZ CYCLES TOKENS READ_BYTES WRITE_BYTES\n"
              "loader --case PROFILE MHZ MMIO MMIO_OFF DDR DDR_OFF APERTURE INIT NPC VC SRAM DUMP SERIAL READ_BYTES WRITE_BYTES\n"
              "loader --case-sc (all --case arguments) SC_BIN\n"
              "loader --stage MMIO MMIO_OFF DDR DDR_OFF POOL WEIGHT_IMAGE\n"
              "loader --ps MHZ MMIO MMIO_OFF DDR DDR_OFF POOL NPC VC FRAME_OFF SEED0 SEED1 STEPS\n",stderr);
        return 2;
    }
    return 0;
}
