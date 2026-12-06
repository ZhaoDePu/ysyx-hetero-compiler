#define _FILE_OFFSET_BITS 64
#define _POSIX_C_SOURCE 200809L
#include "../../runtime/include/valence_cbuf_high_uapi.h"

#include <assert.h>
#include <errno.h>
#include <stdlib.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

static struct valence_cbuf_info info;
static struct valence_cbuf_high_caps caps;
static void *mapped;
static size_t mapping_size;
static uint64_t mapping_start;
static unsigned max_maps,live_maps,reads,writes,maps;
static int fail_whole;

static int test_ioctl(int fd,unsigned long code,...)
{
    assert(fd>=0);
    va_list args;
    va_start(args,code);
    void *out=va_arg(args,void *);
    va_end(args);
    if(code==VALENCE_CBUF_IOC_GET_INFO){ memcpy(out,&info,sizeof(info));return 0; }
    if(code==VALENCE_CBUF_IOC_HIGH_CAPS){ memcpy(out,&caps,sizeof(caps));return 0; }
    if(code==VALENCE_CBUF_IOC_SYNC_FOR_CPU || code==VALENCE_CBUF_IOC_SYNC_FOR_DEVICE){
        const struct valence_cbuf_sync *sync=out;
        assert(live_maps==1 && !sync->flags && !sync->reserved && sync->length);
        assert(sync->offset>=mapping_start && sync->offset+sync->length<=mapping_start+mapping_size);
        if(code==VALENCE_CBUF_IOC_SYNC_FOR_CPU) reads++;
        else writes++;
        return 0;
    }
    return -1;
}

static void *test_mmap(void *addr,size_t len,int prot,int flags,int fd,off_t off)
{
    if(fail_whole && len==info.pool_size){ errno=ENOMEM;return MAP_FAILED; }
    if(live_maps || (caps.features&VALENCE_CBUF_WINDOWED && len>caps.max_mmap_bytes)){
        errno=EINVAL;
        return MAP_FAILED;
    }
    void *p=mmap(addr,len,prot,flags,fd,off);
    if(p!=MAP_FAILED){
        mapped=p;
        mapping_size=len;
        mapping_start=(uint64_t)off;
        live_maps++;
        if(live_maps>max_maps) max_maps=live_maps;
        maps++;
    }
    return p;
}

static int test_munmap(void *addr,size_t len)
{
    assert(live_maps==1 && addr==mapped && len==mapping_size);
    live_maps--;
    return munmap(addr,len);
}

#define ioctl test_ioctl
#define mmap test_mmap
#define munmap test_munmap
#define main production_board_main
#include "../../runtime/gen3_v32/linux.c"
#undef main
#undef ioctl
#undef mmap
#undef munmap

int main(void)
{
    uint64_t base,span,window;
    int dma;
    info=(struct valence_cbuf_info){1,64,UINT64_C(0x40000000),UINT64_C(0x20000000)};
    assert(!cbuf_info(0,&base,&span,&window,&dma));
    assert(!dma && base==UINT64_C(0x40000000) && span==window && span==UINT64_C(0x20000000));
    info=(struct valence_cbuf_info){2,64,UINT64_C(0x800000000),UINT64_C(0x60000000)};
    caps=(struct valence_cbuf_high_caps){2,VALENCE_CBUF_CPU_ONLY,UINT64_C(0x60000000),0};
    assert(cbuf_info(0,&base,&span,&window,&dma));
    caps.features=0;
    assert(cbuf_info(0,&base,&span,&window,&dma));
    caps.features=VALENCE_CBUF_GEN3_DMA|VALENCE_CBUF_CPU_ONLY;
    assert(cbuf_info(0,&base,&span,&window,&dma));
    caps.features=VALENCE_CBUF_GEN3_DMA;
    assert(!cbuf_info(0,&base,&span,&window,&dma));
    assert(dma && base==UINT64_C(0x800000000) && span==window && span==UINT64_C(0x60000000));
    info.pool_size+=4096;
    assert(cbuf_info(0,&base,&span,&window,&dma));
    info.pool_size=16384;
    caps.features=VALENCE_CBUF_WINDOWED|VALENCE_CBUF_GEN3_DMA;
    caps.max_mmap_bytes=4096;
    assert(!cbuf_info(0,&base,&span,&window,&dma));
    assert(window==4096 && span==16384);

    FILE *f=tmpfile();
    assert(f && !ftruncate(fileno(f),16384));
    struct linux_io io={.pool={.fd=fileno(f),.address=base,.size=16384,.window=4096},.cached=1};
    uint8_t data[5056],result[5056];
    for(size_t i=0;i<sizeof(data);i++) data[i]=(uint8_t)(i*131+1);
    assert(!pool_transfer(&io,64,sizeof(data),POOL_WRITE,data,NULL));
    assert(pool_copy(&io,8,8192+64,sizeof(data)));
    assert(!pool_copy(&io,64,8192+64,sizeof(data)));
    memset(result,0,sizeof(result));
    assert(!pool_transfer(&io,8192+64,sizeof(result),POOL_READ,result,NULL));
    assert(!memcmp(result,data,sizeof(result)));
    assert(!pool_transfer(&io,8192+64,sizeof(result),POOL_ZERO,NULL,NULL));
    memset(result,0xff,sizeof(result));
    assert(!pool_transfer(&io,8192+64,sizeof(result),POOL_READ,result,NULL));
    for(size_t i=0;i<sizeof(result);i++) assert(result[i]==0);
    assert(pool_transfer(&io,16380,8,POOL_READ,result,NULL));
    assert(!live_maps && max_maps==1 && reads==6 && writes==6 && maps==12);
    assert(!fclose(f));
    char path[4096];
    const char *tmp=getenv("TMPDIR");
    const int path_len=snprintf(path,sizeof(path),"%s/cbuf-test.XXXXXX",tmp?tmp:"/tmp");
    assert(path_len>0 && (size_t)path_len<sizeof(path));
    const int fd=mkstemp(path);
    assert(fd>=0 && !ftruncate(fd,2*HIGH_FALLBACK_WINDOW));
    info=(struct valence_cbuf_info){1,64,UINT64_C(0x40000000),16384};
    caps.features=0;
    assert(!open_map(&io.pool,path,1) && io.pool.mem && !io.pool.gen3_dma);
    assert(!pool_transfer(&io,64,sizeof(data),POOL_WRITE,data,NULL));
    assert(!pool_transfer(&io,64,sizeof(result),POOL_READ,result,NULL));
    assert(!memcmp(data,result,sizeof(data)));
    close_map(&io.pool);
    info=(struct valence_cbuf_info){2,64,UINT64_C(0x800000000),2*HIGH_FALLBACK_WINDOW};
    caps=(struct valence_cbuf_high_caps){2,VALENCE_CBUF_GEN3_DMA,info.pool_size,0};
    assert(!open_map(&io.pool,path,1) && io.pool.mem && io.pool.gen3_dma);
    assert(!pool_transfer(&io,64,sizeof(data),POOL_WRITE,data,NULL));
    assert(!pool_transfer(&io,64,sizeof(result),POOL_READ,result,NULL));
    assert(!memcmp(data,result,sizeof(data)));
    close_map(&io.pool);
    fail_whole=1;
    assert(!open_map(&io.pool,path,1) && !io.pool.mem && io.pool.window==HIGH_FALLBACK_WINDOW);
    const uint64_t far=HIGH_FALLBACK_WINDOW+64u;
    assert(!pool_transfer(&io,far,sizeof(data),POOL_WRITE,data,NULL));
    assert(!pool_transfer(&io,far,sizeof(result),POOL_READ,result,NULL));
    assert(!memcmp(data,result,sizeof(data)));
    close_map(&io.pool);
    assert(!close(fd) && !unlink(path));
    puts("PASS cbuf v1, GEN3_DMA, CPU_ONLY/missing-DMA rejection, whole mmap and single-window fallback sync");
    return 0;
}
