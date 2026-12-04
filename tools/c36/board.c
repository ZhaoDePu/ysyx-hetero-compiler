#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64

#include "runner.h"
#include "../c30/loader_core.h"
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

enum { MMIO_SIZE=65536, STATUS=3, START=4, CONTROL=5, WATCHDOG=6, EPOCH=10,
       CYC_LO=8, CYC_HI=9, TCM=0x1000/4, VC=0x5000/4 };

struct options {
    const char *stages, *weights, *uio, *mem, *iomem_snapshot;
    uint64_t ddr_base, ddr_size, mmio_offset;
    uint32_t hz;
    unsigned steps;
    int audit;
};

static uint64_t monotonic_ns(void)
{
    struct timespec stamp;
    if(clock_gettime(CLOCK_MONOTONIC,&stamp)) return 0;
    return (uint64_t)stamp.tv_sec*1000000000u+(uint64_t)stamp.tv_nsec;
}

static void barrier(void)
{
#if defined(__aarch64__)
    __asm__ volatile("dsb sy" ::: "memory");
#else
    __sync_synchronize();
#endif
}

static uint32_t u32(const uint8_t *p)
{
    return (uint32_t)p[0]|(uint32_t)p[1]<<8|(uint32_t)p[2]<<16|(uint32_t)p[3]<<24;
}

static void upload(volatile uint32_t *w,const uint8_t *src,size_t count)
{
    for(size_t i=0;i<count;i+=4) w[i/4]=u32(src+i);
}

static int launch(void *opaque,const struct c36_memory *m,const struct c36_stage *s,uint64_t *cycles)
{
    volatile uint32_t *r=opaque;
    const uint32_t epoch=r[EPOCH];
    (void)m;
    if(r[STATUS]&1u || epoch>=UINT32_MAX-1u) return -1;
    const uint64_t first=monotonic_ns();
    upload(r+TCM,s->npc,s->npc_n);
    upload(r+VC,s->vc,s->vc_n);
    barrier();
    const uint64_t started=monotonic_ns();
    if(!first || started<first) return -1;
    r[START]=4;
    barrier();
    r[START]=1;
    barrier();
    const struct timespec interval={0,50000};
    while(monotonic_ns()-started<UINT64_C(120000000000)) {
        const uint32_t seen=r[EPOCH],status=r[STATUS],verify=r[EPOCH];
        if(seen==verify) {
            const int result=c30_completion(epoch+1u,seen,status);
            if(result<0) return -1;
            if(result==1) {
                const uint32_t high=r[CYC_HI],low=r[CYC_LO];
                if(high!=r[CYC_HI] || seen!=r[EPOCH]) continue;
                barrier();
                *cycles=(uint64_t)high<<32|low;
                printf("{\"event\":\"stage\",\"stage\":%" PRIu32 ",\"epoch\":%" PRIu32
                       ",\"cycles\":%" PRIu64 ",\"reload_ns\":%" PRIu64
                       ",\"host_stage_ns\":%" PRIu64 "}\n",
                       s->meta[C36_INDEX],seen,*cycles,started-first,monotonic_ns()-first);
                return *cycles ? 0:-1;
            }
        }
        nanosleep(&interval,NULL);
    }
    return -1;
}

static int number(const char *s,uint64_t *value)
{
    if(!s || *s<'0' || *s>'9') return -1;
    char *end;
    errno=0;
    unsigned long long v=strtoull(s,&end,0);
    if(errno || *end) return -1;
    *value=v;
    return 0;
}

static int parse(struct options *o,int argc,char **arg)
{
    o->mem="/dev/uio1";
    o->hz=149975887u;
    o->steps=1;
    for(int i=1;i<argc;++i) {
        const char *key=arg[i];
        if(!strcmp(key,"--check-window")) {o->audit=1;continue;}
        if(++i>=argc) return -1;
        if(!strcmp(key,"--stages")) o->stages=arg[i];
        else if(!strcmp(key,"--weights")) o->weights=arg[i];
        else if(!strcmp(key,"--uio")) o->uio=arg[i];
        else if(!strcmp(key,"--memory-device")) o->mem=arg[i];
        else if(!strcmp(key,"--iomem-snapshot")) o->iomem_snapshot=arg[i];
        else {
            uint64_t n;
            if(number(arg[i],&n)) return -1;
            if(!strcmp(key,"--ddr-base")) o->ddr_base=n;
            else if(!strcmp(key,"--ddr-size")) o->ddr_size=n;
            else if(!strcmp(key,"--mmio-offset")) o->mmio_offset=n;
            else if(!strcmp(key,"--steps") && n>0 && n<=128) o->steps=(unsigned)n;
            else if(!strcmp(key,"--clk-hz") && n>0 && n<=UINT32_MAX) o->hz=(uint32_t)n;
            else return -1;
        }
    }
    return 0;
}

static int devmap(const char *path,uint64_t offset,size_t bytes,int lock,void **mem)
{
    long page=sysconf(_SC_PAGESIZE);
    if(page<=0 || offset%(uint64_t)page || offset>INT64_MAX-(uint64_t)bytes) return -1;
    const int fd=open(path,O_RDWR|O_SYNC|O_CLOEXEC);
    if(fd<0) return -1;
    struct stat st;
    if(fstat(fd,&st) || !S_ISCHR(st.st_mode) || (lock && flock(fd,LOCK_EX|LOCK_NB))) {
        close(fd);
        return -1;
    }
    *mem=mmap(NULL,bytes,PROT_READ|PROT_WRITE,MAP_SHARED,fd,(off_t)offset);
    if(*mem==MAP_FAILED) {close(fd);return -1;}
    return fd;
}

static int uio_ddr_map(const char *device,const char *field,uint64_t *value)
{
    char path[128];
    if(strncmp(device,"/dev/uio",8)) return -1;
    const char *name=device+8;
    if(!*name || name[strspn(name,"0123456789")]) return -1;
    const int n=snprintf(path,sizeof(path),"/sys/class/uio/uio%s/maps/map0/%s",name,field);
    if(n<0 || (size_t)n>=sizeof(path)) return -1;
    FILE *file=fopen(path,"r");
    if(!file) return -1;
    const int valid=fscanf(file,"%" SCNx64,value)==1;
    return fclose(file) || !valid ? -1:0;
}

static int map_ddr(const struct options *o,void **raw,uint8_t **pool,size_t *length)
{
    uint64_t mmap_offset=o->ddr_base, padding=0;
    if(strcmp(o->mem,"/dev/mem")) {
        uint64_t base, bytes, uio_offset;
        if(uio_ddr_map(o->mem,"addr",&base) || uio_ddr_map(o->mem,"size",&bytes)
           || uio_ddr_map(o->mem,"offset",&uio_offset) || uio_offset
           || o->ddr_base<base || (padding=o->ddr_base-base)>bytes || o->ddr_size>bytes-padding)
            return -1;
        mmap_offset=0;
    }
    if(padding>SIZE_MAX-o->ddr_size) return -1;
    *length=(size_t)(padding+o->ddr_size);
    const int fd=devmap(o->mem,mmap_offset,*length,1,raw);
    if(fd>=0) *pool=(uint8_t *)*raw+padding;
    return fd;
}

int main(int argc,char **arg)
{
    struct options o={0};
    uint64_t last;
    if(argc==2 && !strcmp(arg[1],"--version")) {puts("valence_gen2_e2e C36P/1");return 0;}
    if(parse(&o,argc,arg) || c36_window(o.ddr_base,o.ddr_size,&last)
       || (!o.audit && (!o.stages || !o.weights || !o.uio || o.iomem_snapshot))) {
        fputs("usage: valence_gen2_e2e --stages DIR --weights FILE --uio /dev/uioX --ddr-base ADDR --ddr-size N [--memory-device /dev/uio1|/dev/mem] [--clk-hz HZ] [--steps N]\n"
              "       valence_gen2_e2e --check-window --ddr-base ADDR --ddr-size N [--iomem-snapshot FILE]\n",stderr);
        return 2;
    }
    if((!o.audit || o.iomem_snapshot) &&
       c36_check_iomem(o.iomem_snapshot ? o.iomem_snapshot : "/proc/iomem",o.ddr_base,last)) {
        fputs("DDR aperture conflicts with Linux resources or /proc/iomem is unreadable\n",stderr);
        return 2;
    }
    if(o.audit) {
        printf("{\"base\":%" PRIu64 ",\"limit\":%" PRIu64 ",\"size\":%" PRIu64 "}\n",o.ddr_base,last,o.ddr_size);
        return 0;
    }
    void *mmio;
    const int uio=devmap(o.uio,o.mmio_offset,MMIO_SIZE,1,&mmio);
    if(uio<0) {fputs("P2C register mmap/lock failed\n",stderr);return 1;}
    volatile uint32_t *r=mmio;
    enum c30_profile found;
    if(c30_identify(r[0],r[1],r[2],r[16],C30_P2C,&found) || r[STATUS]&1u) {
        fputs("P2C identity or idle check failed\n",stderr);
        munmap(mmio,MMIO_SIZE); close(uio);return 1;
    }
    void *mapped;
    uint8_t *pool;
    size_t length;
    const int mem=map_ddr(&o,&mapped,&pool,&length);
    if(mem<0) {fputs("reserved DDR mmap failed\n",stderr);munmap(mmio,MMIO_SIZE);close(uio);return 1;}
    for(unsigned i=0;i<8;++i) r[(0x110u+20u*i)/4]=0;
    r[0x100/4]=(uint32_t)o.ddr_base;
    r[0x104/4]=(uint32_t)(o.ddr_base>>32);
    r[0x108/4]=(uint32_t)last;
    r[0x10c/4]=(uint32_t)(last>>32);
    r[0x110/4]=1;
    r[CONTROL]=2;
    r[WATCHDOG]=0;
    barrier();
    const struct c36_memory arena={pool,o.ddr_base,o.ddr_size,1};
    const uint64_t started=monotonic_ns();
    int status=c36_run(o.stages,o.weights,&arena,o.hz,o.steps,launch,(void *)r);
    if(!(r[STATUS]&1u)) {r[START]=4;barrier();}
    if(status) fprintf(stderr,"C36 stage/transaction rejected (%d)\n",status);
    else printf("{\"event\":\"done\",\"tokens\":%u,\"wall_ns_including_weight_upload\":%" PRIu64 "}\n",
                o.steps,monotonic_ns()-started);
    munmap(mapped,length);
    close(mem);
    munmap(mmio,MMIO_SIZE);
    close(uio);
    return status ? 1:0;
}
