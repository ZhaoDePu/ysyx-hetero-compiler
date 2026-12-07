#define _FILE_OFFSET_BITS 64
#define _POSIX_C_SOURCE 200809L

#include "board.h"
#include "adaptive.h"
#include "draft.h"
#include "pfx.h"
#include "../include/valence_cbuf_high_uapi.h"
#include "../../tools/c25/scalemac.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define BOARD_BASE UINT64_C(0xa0000000)
#define STATE_MIN UINT64_C(20201472)
#define KV_RECORD 1088u
#define HIGH_FALLBACK_WINDOW (128u*1024u*1024u)

struct mapping { int fd; uint64_t address; size_t size,window; void *mem; int gen3_dma; };
struct linux_io {
    struct mapping control,pool,bond;
    int cached;
    unsigned raw_input;
    uint64_t offset[G44_REGIONS],size[G44_REGIONS];
    unsigned head_w,head_meta,hidden,max_ctx;
    const char *input_file;
    struct g49_ledger ledger;
    uint32_t kv_valid[2];
    uint64_t target_copy_bytes,host_sync_ns;
};
struct options {
    const char *uio,*bond,*pool,*program,*tcm,*w4,*meta,*aux,*fp16,*drafts,*input,*official_dir;
    uint32_t token,steps,cap_probe,reset_counters,timeout_cycles,poll_limit,p5m2_build;
    double mhz;
    unsigned mtp,prefill_chunk;
    const char *prompt_tokens;
    enum draft_mode draft;
    enum mtp_policy mtp_mode;
    const char *telemetry_json;
};

static volatile sig_atomic_t interrupted;

static void stop(int sig)
{
    (void)sig;
    interrupted=1;
}

static uint32_t le32(const uint8_t *p)
{
    return p[0] | (uint32_t)p[1]<<8 | (uint32_t)p[2]<<16 | (uint32_t)p[3]<<24;
}
static uint32_t read_reg(void *ctx,unsigned r)
{
    struct linux_io *b=ctx;
    const volatile uint32_t *base=b->control.mem;
    uint32_t v=base[r/4];
    __sync_synchronize();
    return r==G44_STATUS && interrupted ? v|G44_FAULT : v;
}
static void write_reg(void *ctx,unsigned r,uint32_t value)
{
    struct linux_io *b=ctx;
    volatile uint32_t *base=b->control.mem;
    __sync_synchronize();
    base[r/4]=value;
    __sync_synchronize();
}
static void wait_poll(void *unused)
{
    const struct timespec delta={0,50000};
    (void)unused;
    nanosleep(&delta,NULL);
}

static int sync_pool(const struct linux_io *b,uint64_t off,uint64_t len,int cpu)
{
    if(!len) return 0;
    if(off>b->pool.size || len>b->pool.size-off) return -1;
    if(!b->cached){ __sync_synchronize(); return 0; }
    struct valence_cbuf_sync range={off,len,0,0};
    const unsigned long op=cpu?VALENCE_CBUF_IOC_SYNC_FOR_CPU:VALENCE_CBUF_IOC_SYNC_FOR_DEVICE;
    return ioctl(b->pool.fd,op,&range);
}
static int number(const char *s,uint64_t *value)
{
    char *end;
    errno=0;
    if(!s || *s=='-') return -1;
    const unsigned long long v=strtoull(s,&end,0);
    if(errno || end==s || *end) return -1;
    *value=v;
    return 0;
}
static int map_info(const char *path,const char *item,uint64_t *value)
{
    const char *name=strrchr(path,'/');
    char file[128],line[64];
    if(!name || strncmp(name+1,"uio",3) || !name[4] ||
       strspn(name+4,"0123456789")!=strlen(name+4) ||
       snprintf(file,sizeof(file),"/sys/class/uio/%s/maps/map0/%s",name+1,item)>=(int)sizeof(file))
        return -1;
    FILE *f=fopen(file,"r");
    if(!f) return -1;
    const char *ok=fgets(line,sizeof(line),f);
    const int close_ok=fclose(f);
    if(!ok || close_ok) return -1;
    line[strcspn(line,"\r\n")]=0;
    return number(line,value);
}
static int cbuf_info(int fd,uint64_t *base,uint64_t *span,uint64_t *window,int *gen3_dma)
{
    const uint64_t low=UINT64_C(0x40000000),low_end=UINT64_C(0x60000000);
    const uint64_t high=UINT64_C(0x800000000),high_end=UINT64_C(0x860000000);
    struct valence_cbuf_info info={0};
    if(ioctl(fd,VALENCE_CBUF_IOC_GET_INFO,&info)) return -1;
    if(info.cacheline_bytes!=64 || !info.pool_size || ((info.phys_base|info.pool_size)&4095))
        return -1;
    *base=info.phys_base;
    *span=info.pool_size;
    *window=info.pool_size;
    *gen3_dma=0;
    if(info.abi_version==VALENCE_CBUF_ABI_VER)
        return *base>=low && *base<low_end && *span<=low_end-*base ? 0:-1;
    if(info.abi_version!=VALENCE_CBUF_HIGH_ABI || *base<high || *base>=high_end ||
       *span>high_end-*base) return -1;
    struct valence_cbuf_high_caps caps={0};
    if(ioctl(fd,VALENCE_CBUF_IOC_HIGH_CAPS,&caps) || caps.abi_version!=VALENCE_CBUF_HIGH_ABI ||
       caps.reserved || !caps.max_mmap_bytes || caps.max_mmap_bytes>*span || caps.max_mmap_bytes%4096)
        return -1;
    if(caps.features&VALENCE_CBUF_CPU_ONLY){
        fputs("High cbuf declares CPU_ONLY. A DMA-enabled Gen3 driver is required.\n",stderr);
        return -1;
    }
    if(!(caps.features&VALENCE_CBUF_GEN3_DMA)){
        fputs("High cbuf does not advertise GEN3_DMA.\n",stderr);
        return -1;
    }
    *gen3_dma=1;
    if(!(caps.features&VALENCE_CBUF_WINDOWED) && caps.max_mmap_bytes!=*span) return -1;
    *window=caps.max_mmap_bytes;
    return 0;
}

static int open_map(struct mapping *m,const char *path,int cbuf)
{
    uint64_t span=0;
    m->fd=open(path,O_RDWR|O_SYNC|O_CLOEXEC);
    if(m->fd<0 || flock(m->fd,LOCK_EX|LOCK_NB)) return -1;
    uint64_t window=0;
    if(cbuf){
        if(cbuf_info(m->fd,&m->address,&span,&window,&m->gen3_dma)) return -1;
    } else {
        uint64_t offset;
        if(map_info(path,"addr",&m->address) || map_info(path,"size",&span) ||
           map_info(path,"offset",&offset) || offset)
            return -1;
    }
    if(!span || span>SIZE_MAX || !m->address || m->address>UINT64_MAX-span) return -1;
    if(cbuf){
        const long page=sysconf(_SC_PAGESIZE);
        if(page<=0 || span%(size_t)page || window%(size_t)page || m->address%(size_t)page) return -1;
    }
    m->size=(size_t)span;
    m->window=cbuf?(size_t)window:m->size;
    if(m->window==m->size){
        m->mem=mmap(NULL,m->size,PROT_READ|PROT_WRITE,MAP_SHARED,m->fd,0);
        if(m->mem==MAP_FAILED){
            if(!m->gen3_dma || m->size<=HIGH_FALLBACK_WINDOW ||
               (errno!=ENOMEM && errno!=ENXIO && errno!=EAGAIN && errno!=EINVAL)) return -1;
            /* The driver advertised a whole VMA. A local mapping-resource
             * failure can still use its smaller, one-live-VMA requests. */
            m->mem=NULL;
            m->window=HIGH_FALLBACK_WINDOW;
        }
    }
    return 0;
}
static void close_map(struct mapping *m)
{
    if(m->mem!=MAP_FAILED && m->mem) munmap(m->mem,m->size);
    if(m->fd>=0) close(m->fd);
}

enum pool_access { POOL_PEEK, POOL_READ, POOL_WRITE, POOL_ZERO, POOL_FILE };

static int pool_transfer(const struct linux_io *b,uint64_t off,size_t bytes,
                         enum pool_access op,void *buffer,FILE *file)
{
    const struct mapping *m=&b->pool;
    const long page=sysconf(_SC_PAGESIZE);
    if(page<=0 || off>m->size || bytes>m->size-off ||
       (!m->mem && (!m->window || m->window%(size_t)page || m->size%(size_t)page))) return -1;
    size_t done=0;
    while(done<bytes){
        const uint64_t current=off+done;
        const size_t within=m->mem?0:(size_t)(current%(size_t)page);
        size_t n=bytes-done,map_len=0;
        uint8_t *data=NULL;
        if(m->mem) data=(uint8_t *)m->mem+current;
        else {
            if(n>m->window-within) n=m->window-within;
            map_len=(within+n+(size_t)page-1)/(size_t)page*(size_t)page;
            void *ptr=mmap(NULL,map_len,PROT_READ|PROT_WRITE,MAP_SHARED,m->fd,
                           (off_t)(current-within));
            if(ptr==MAP_FAILED) return -1;
            data=(uint8_t *)ptr+within;
        }
        int bad=0;
        if(op==POOL_READ) bad=sync_pool(b,current,n,1);
        if(!bad){
            if(op==POOL_READ || op==POOL_PEEK) memcpy((uint8_t *)buffer+done,data,n);
            else if(op==POOL_WRITE) memcpy(data,(const uint8_t *)buffer+done,n);
            else if(op==POOL_ZERO) memset(data,0,n);
            else if(fread(data,1,n,file)!=n) bad=-1;
            if(!bad && (op==POOL_WRITE || op==POOL_ZERO || op==POOL_FILE))
                bad=sync_pool(b,current,n,0);
        }
        if(map_len && munmap(data-within,map_len)) bad=-1;
        if(bad) return -1;
        done+=n;
    }
    return 0;
}

static int pool_copy(const struct linux_io *b,uint64_t from,uint64_t to,size_t bytes)
{
    /* The current DMA-written record must share no cacheline with CPU
     * history writes. Both ends and the record length are 64 B aligned. */
    if((from|to|bytes)&63u) return -1;
    if(from>b->pool.size || bytes>b->pool.size-from ||
       to>b->pool.size || bytes>b->pool.size-to) return -1;
    if(b->pool.mem){
        uint8_t *pool=b->pool.mem;
        if(sync_pool(b,from,bytes,1)) return -1;
        memcpy(pool+to,pool+from,bytes);
        return sync_pool(b,to,bytes,0);
    }
    /* v2 windowed cbuf allows a single VMA. Release the source before
     * mapping the destination, keeping only a bounded host buffer. */
    uint8_t copy[65536];
    while(bytes){
        const size_t n=bytes<sizeof(copy)?bytes:sizeof(copy);
        if(pool_transfer(b,from,n,POOL_READ,copy,NULL) ||
           pool_transfer(b,to,n,POOL_WRITE,copy,NULL)) return -1;
        from+=n;
        to+=n;
        bytes-=n;
    }
    return 0;
}

static uint32_t embedding_word(const uint8_t *weights,const uint8_t *meta,unsigned lane,unsigned k)
{
    const int code=(weights[(k/4)*32+2*lane+(k%4)/2]>>(4*(k&1)))&15;
    const int zp=(meta[32+lane/2]>>(4*(lane&1)))&15;
    const half_scale scale=half_decode(meta[2*lane]|(unsigned)meta[2*lane+1]<<8);
    const int64_t acc=scale_term(code-zp,(half_scale){16384,0},scale,0);
    const float f=(float)(acc<INT32_MIN?INT32_MIN:acc>INT32_MAX?INT32_MAX:(int32_t)acc)*0x1p-16f;
    uint32_t result;
    memcpy(&result,&f,sizeof(result));
    return result;
}
static int stage_embedding(const struct linux_io *b,volatile uint32_t *out,uint32_t token)
{
    const unsigned groups=b->hidden/64,lane=token%16;
    const uint64_t row=(uint64_t)(token/16)*groups;
    const uint64_t w=b->offset[G44_W4]+b->head_w+512*row;
    const uint64_t m=b->offset[G44_META]+b->head_meta+40*row;
    uint8_t wbuf[32*512],mbuf[32*40];
    const uint8_t *weights=wbuf,*meta=mbuf;
    if(b->pool.mem){
        weights=(const uint8_t *)b->pool.mem+w;
        meta=(const uint8_t *)b->pool.mem+m;
    } else if(pool_transfer(b,w,groups*512,POOL_PEEK,wbuf,NULL) ||
              pool_transfer(b,m,groups*40,POOL_PEEK,mbuf,NULL)) return -1;
    for(unsigned group=0;group<groups;group++)
        for(unsigned k=0;k<64;k++)
            out[group*64+k]=embedding_word(weights+512*group,meta+40*group,lane,k);
    return 0;
}

static uint64_t monotonic_ns(void)
{
    struct timespec t;
    if(clock_gettime(CLOCK_MONOTONIC,&t)) return 0;
    return (uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;
}

static int timed_pool_copy(struct linux_io *b,uint64_t from,uint64_t to,size_t bytes)
{
    const uint64_t before=monotonic_ns();
    const int rc=pool_copy(b,from,to,bytes);
    b->host_sync_ns+=monotonic_ns()-before;
    return rc;
}

static int target_mirror(struct linux_io *b,unsigned active,uint32_t pos)
{
    if(active>=2 || pos>b->max_ctx) return -1;
    const unsigned shadow=active^1u;
    const uint32_t from_pos=b->kv_valid[shadow];
    if(from_pos>pos || pos-from_pos>4 || b->kv_valid[active]>pos) return -1;
    if(from_pos!=pos){
        const size_t bytes=(size_t)(pos-from_pos)*KV_RECORD;
        for(unsigned layer=0;layer<6;layer++){
            const uint64_t bias=((uint64_t)layer*b->max_ctx+from_pos)*KV_RECORD;
            if(timed_pool_copy(b,b->offset[G44_KV0+active]+bias,
                                b->offset[G44_KV0+shadow]+bias,bytes)) return -1;
            b->target_copy_bytes+=bytes;
        }
    }
    /* The current active bank was published only after all B responses.
     * A rejected suffix may exist beyond pos and remains outside the cursor. */
    b->kv_valid[active]=b->kv_valid[shadow]=pos;
    return 0;
}

static int report_json(FILE *out,const struct linux_io *io,double prefill,
                       unsigned switches,unsigned position,double mhz)
{
    if(!out) return 0;
    const struct g49_ledger *l=&io->ledger;
    const double per_ms=mhz*1000;
    return fprintf(out,"{\"pos\":%u,\"prefill_ms\":%.3f,\"target_pl_ms\":%.3f,"
                       "\"draft_pl_ms\":%.3f,\"repair_pl_ms\":%.3f,\"host_sync_ms\":%.3f,"
                       "\"target_wall_ms\":%.3f,\"draft_wall_ms\":%.3f,\"repair_wall_ms\":%.3f,"
                       "\"mtp_mode_switches\":%u,\"kv_sync_bytes\":%" PRIu64 ",\"jobs\":%" PRIu64 ","
                       "\"hw_cycles_u64\":{\"wall\":%" PRIu64 ",\"tc\":%" PRIu64
                       ",\"dne\":%" PRIu64 ",\"vpu_gqa\":%" PRIu64 ",\"wse_hol\":%" PRIu64 "}}\n",
                   position,prefill,l->cycles[G49_TARGET]/per_ms,l->cycles[G49_DRAFT]/per_ms,
                   l->cycles[G49_REPAIR]/per_ms,io->host_sync_ns/1e6,
                   l->elapsed_ns[G49_TARGET]/1e6,l->elapsed_ns[G49_DRAFT]/1e6,l->elapsed_ns[G49_REPAIR]/1e6,
                   switches,io->target_copy_bytes,l->jobs,
                   l->cycles[G49_TARGET]+l->cycles[G49_DRAFT]+l->cycles[G49_REPAIR],
                   l->counters[5][0],l->counters[5][1],l->counters[5][2],l->counters[4][0])<0 || fflush(out);
}

static int stage(void *ctx,const uint32_t *tokens,unsigned m,unsigned position,unsigned commit_bank)
{
    struct linux_io *b=ctx;
    volatile uint32_t *bond=b->bond.mem;
    if(interrupted || !bond || bond==MAP_FAILED || 16384u+4u*m*b->hidden>b->bond.size) return -1;
    if(b->raw_input) {
        uint8_t raw[8192];
        FILE *f=fopen(b->input_file,"rb");
        size_t bytes=4u*b->hidden;
        if(!f || m!=1) { if(f) fclose(f); return -1; }
        const int ok=fread(raw,1,bytes,f)==bytes && fgetc(f)==EOF && !ferror(f);
        const int closed=fclose(f);
        if(!ok || closed) return -1;
        for(unsigned k=0;k<b->hidden;k++) bond[4096+k]=le32(raw+k*4);
    } else {
        for(unsigned lane=0;lane<m;lane++){
            if(tokens[lane]>=G3_VOCAB ||
               stage_embedding(b,bond+4096+lane*b->hidden,tokens[lane])) return -1;
        }
    }
    __sync_synchronize();
    return commit_bank<2?target_mirror(b,commit_bank,position):0;
}

static int read_file(const char *file,uint8_t *buffer,size_t cap,size_t *length)
{
    FILE *f=fopen(file,"rb");
    if(!f) return -1;
    /* Exact-capacity images are legal. A single extra byte is rejected. */
    *length=fread(buffer,1,cap,f);
    const int bad=fgetc(f)!=EOF || ferror(f);
    const int closed=fclose(f);
    return bad||closed?-1:0;
}
static int file_size(const char *name,uint64_t *result)
{
    struct stat st;
    if(!name || stat(name,&st) || !S_ISREG(st.st_mode) || st.st_size<=0) return -1;
    *result=(uint64_t)st.st_size;
    return 0;
}
static int load_pool(struct linux_io *b,const char *name,unsigned i)
{
    FILE *file=fopen(name,"rb");
    if(!file) return -1;
    const int bad=pool_transfer(b,b->offset[i],(size_t)b->size[i],POOL_FILE,NULL,file) ||
                  fgetc(file)!=EOF || ferror(file);
    const int closed=fclose(file);
    return bad || closed ? -1:0;
}

static int clear_state(struct linux_io *b)
{
    for(unsigned i=G44_STATE0;i<=G44_KV1;i++)
        if(pool_transfer(b,b->offset[i],(size_t)b->size[i],POOL_ZERO,NULL,NULL)) return -1;
    b->kv_valid[0]=b->kv_valid[1]=0;
    return 0;
}

static int directory_valid(const uint8_t *aux,uint64_t bytes)
{
    if(bytes<1664 || le32(aux)!=0x58554133 || le32(aux+4)!=G44_ABI ||
       le32(aux+8)!=24 || le32(aux+12)!=64) return -1;
    const unsigned h=le32(aux+16), max_ctx=le32(aux+44);
    const unsigned width=4*h;
    if((h!=1024 && h!=2048) || le32(aux+20)!=(h==1024?3584u:6144u) ||
       le32(aux+24)!=8 || le32(aux+28)!=2 || le32(aux+32)!=256 ||
       le32(aux+36)!=16 || le32(aux+40)!=64 || !max_ctx || max_ctx>32768 ||
       le32(aux+56) || le32(aux+60)) return -1;
    unsigned dn=0,kv=0;
    for(unsigned l=0;l<25;l++){
        const uint8_t *row=aux+64*(l+1);
        const unsigned type=le32(row),expected=l==24?2u:l%4==3?1u:0u;
        if(type!=expected || le32(row+44)!=width) return -1;
        const unsigned lens[6]={width,type<2?width:0,
           type==0?98304u:type==1?1024u:0,type==0?64u:type==1?1024u:0,
           type==0?64u:0,type==0?512u:0};
        if(le32(row+40)!=lens[2]) return -1;
        for(unsigned j=0;j<6;j++){
            const uint32_t v=le32(row+4*(j+1));
            if(!lens[j]) {if(v!=UINT32_MAX) return -1; continue;}
            if(v%64 || v<1664 || v>bytes || lens[j]>bytes-v) return -1;
        }
        if(type==0){
            const uint32_t off=dn++*(1048576u+73728u);
            if(le32(row+28)!=off || le32(row+32)!=off+1048576 ||
               le32(row+36)!=UINT32_MAX) return -1;
        } else {
            if(le32(row+28)!=UINT32_MAX || le32(row+32)!=UINT32_MAX ||
               le32(row+36)!=(type==1?kv++*max_ctx*KV_RECORD:UINT32_MAX)) return -1;
        }
        for(unsigned j=12;j<16;j++) if(le32(row+4*j)) return -1;
    }
    return 0;
}

static int aux_header(const char *path,uint8_t header[64])
{
    FILE *f=fopen(path,"rb");
    if(!f) return -1;
    const size_t n=fread(header,1,64,f);
    const int closed=fclose(f);
    return closed || n!=64 || le32(header)!=0x58554133 || le32(header+4)!=G44_ABI ? -1:0;
}

static int arrange(struct linux_io *b,const struct options *o,struct g44_span regions[G44_REGIONS])
{
    if(file_size(o->w4,&b->size[G44_W4]) || file_size(o->meta,&b->size[G44_META]) ||
       file_size(o->aux,&b->size[G44_AUX]) || (o->fp16 && file_size(o->fp16,&b->size[G44_FP16])))
        return -1;
    uint8_t header[64];
    if(aux_header(o->aux,header)) return -1;
    b->hidden=le32(header+16);
    b->max_ctx=le32(header+44);
    if((b->hidden!=1024 && b->hidden!=2048) || !b->max_ctx || b->max_ctx>32768u)
        return -1;
    if(o->fp16 && b->size[G44_FP16]!=(uint64_t)G3_VOCAB*b->hidden*2u) return -1;
    const uint64_t state=(STATE_MIN+4095)&~UINT64_C(4095);
    const uint64_t kv=((uint64_t)6*b->max_ctx*KV_RECORD+4095)&~UINT64_C(4095);
    b->size[G44_STATE0]=b->size[G44_STATE1]=state;
    b->size[G44_KV0]=b->size[G44_KV1]=kv;
    uint64_t cursor=0;
    for(unsigned i=0;i<G44_REGIONS;i++){
        if(!b->size[i]) continue;
        if(cursor>UINT64_MAX-4095) return -1;
        cursor=(cursor+4095)&~UINT64_C(4095);
        if(cursor>b->pool.size || b->size[i]>b->pool.size-cursor) return -1;
        regions[i]=(struct g44_span){b->pool.address+cursor,b->size[i]};
        b->offset[i]=cursor;
        cursor+=b->size[i];
    }
    uint8_t directory[1664];
    if(load_pool(b,o->w4,G44_W4) || load_pool(b,o->meta,G44_META) || load_pool(b,o->aux,G44_AUX) ||
       b->size[G44_AUX]<sizeof(directory) ||
       pool_transfer(b,b->offset[G44_AUX],sizeof(directory),POOL_PEEK,directory,NULL) ||
       directory_valid(directory,b->size[G44_AUX]) ||
       (o->fp16 && load_pool(b,o->fp16,G44_FP16))) return -1;
    return clear_state(b);
}

static int validate_weights(struct linux_io *b,const struct g3_program *p)
{
    const uint32_t n=le32(p->bytes+12),table=le32(p->bytes+20);
    int found=0;
    for(unsigned i=0;i<n;i++){
        const uint8_t *x=p->bytes+table+16*i;
        const uint32_t w=le32(x),meta=le32(x+4),oc=le32(x+8),k=le32(x+12);
        const uint64_t groups=(uint64_t)(oc/16)*(k/64);
        if(w%4096 || meta%8 || !k || k%256 || !oc || oc%16 ||
           (uint64_t)w+512*groups>b->size[G44_W4] ||
           (uint64_t)meta+40*groups>b->size[G44_META]) return -1;
        if(oc==G3_VOCAB && k==b->hidden){
            b->head_w=w;
            b->head_meta=meta;
            found++;
        }
    }
    return found==1?0:-1;
}

struct mtp_plans {
    uint8_t images[3][G3_MAX_IMAGE];
    struct g3_program decoded[3],*by_m[5];
};

static int load_mtp_plans(struct mtp_plans *set,struct g3_program *m1,const char *path,
                          unsigned max_m,uint32_t caps)
{
    set->by_m[1]=m1;
    if(max_m<=1) return 0;
    static const char tail[]="-m1.g3mc.bin";
    char name[4096];
    const size_t n=strlen(path);
    if(!(caps&G44_CAP_MTP) || m1->m!=1 || n<sizeof(tail)-1 || n>=sizeof(name) ||
       strcmp(path+n-(sizeof(tail)-1),tail)) return -1;
    memcpy(name,path,n+1);
    const uint32_t table=le32(m1->bytes+20);
    for(unsigned m=2;m<=max_m;m++){
        name[n-(sizeof(tail)-1)+2]=(char)('0'+m);
        struct g3_program *p=&set->decoded[m-2];
        unsigned char *image=set->images[m-2];
        size_t bytes;
        if(read_file(name,image,G3_MAX_IMAGE,&bytes) || bytes>0x3280 ||
           g44_parse(p,image,bytes,caps) || p->m!=m || (p->flags&3u)!=m1->flags ||
           bytes-le32(image+20)!=m1->size-table ||
           memcmp(image+le32(image+20),m1->bytes+table,m1->size-table)) return -1;
        set->by_m[m]=p;
    }
    return 0;
}

static unsigned supported_mtp(unsigned request,uint32_t caps,enum draft_mode draft)
{
    if(request<=1 || draft==DRAFT_OFF) return 1;
    if(!(caps&G44_CAP_MTP)){
        fputs("MTP_MULTI_M4 unavailable; using M=1.\n",stderr);
        return 1;
    }
    return request;
}

#include "official.inc"

static enum draft_mode select_draft(unsigned m,enum draft_mode option,int official)
{
    if(m<=1) return DRAFT_OFF;
    if(option==DRAFT_MTP && !official){
        fputs("Official MTP unavailable on this build. Using the C47B n-gram path.\n",stderr);
        return DRAFT_NGRAM;
    }
    return option;
}

static void show(const struct g44_mail *m,double mhz,const struct g49_ledger *total,
                 const struct g49_ledger *before)
{
    static const char *const units[6]={"HP0","HP1","HP3","HP3_WR","WSE_FIFO","ENGINE_BUSY"};
    static const char *const labels[6][4]={
        {"ar_wait_cyc","r_valid_cyc","r_backpressure_cyc","max_inflight"},
        {"ar_wait_cyc","r_valid_cyc","r_backpressure_cyc","max_inflight"},
        {"ar_wait_cyc","r_valid_cyc","r_backpressure_cyc","max_inflight"},
        {"aw_cyc","w_valid_cyc","b_count","final_b_drain_cyc"},
        {"reorder_hol_cyc","wgt_fifo_empty_cyc","wgt_fifo_full_cyc","hp3_dyn_rd_ar_count"},
        {"tc_busy_cyc","dne_busy_cyc","vpu_gqa_busy_cyc","disp_stall_cyc"}};
    printf("mbx_cycles=%" PRIu64 " mbx_latency_ms=%.6f mbx=0x%08" PRIx32 "\n",m->cycles,m->cycles/(mhz*1000),m->header);
    for(unsigned i=0;i<4;i++)
        if(m->header&(1u<<i))
            printf("slot%u top1=%" PRIu32 " score=%" PRId32 " fp16=%" PRIu32 " flags=0x%08" PRIx32 "\n",
                   i,m->slot[i].token,(int32_t)m->slot[i].score,m->slot[i].fp16,m->slot[i].flags);
    if(m->header&G44_MAIL_TOP16) for(unsigned i=0;i<16;i++)
        printf("top16[%u]=%" PRIu32 " score=%" PRId32 "\n",i,m->top_ids[i],(int32_t)m->top_scores[i]);
    for(unsigned i=0;i<6;i++){
        printf("%s",units[i]);
        for(unsigned j=0;j<4;j++){
            const uint64_t value=total->counters[i][j];
            printf(" %s=%" PRIu64,labels[i][j],i<3 && j==3?value:value-before->counters[i][j]);
        }
        puts("");
    }
}

static int args(int argc,char **argv,struct options *o)
{
    *o=(struct options){.uio="/dev/uio1",.steps=1,.poll_limit=40000,.mhz=166.665};
    for(int i=1;i<argc;i++){
        const char *k=argv[i];
        if(!strcmp(k,"--probe")) {o->cap_probe=1;continue;}
        if(!strcmp(k,"--reset-counters")) {o->reset_counters=1;continue;}
        if(i+1>=argc) return -1;
        const char *v=argv[++i];
        const char **target=NULL;
        if(!strcmp(k,"--uio")) target=&o->uio;
        else if(!strcmp(k,"--bond-uio")) target=&o->bond;
        else if(!strcmp(k,"--pool-uio") || !strcmp(k,"--cbuf") || !strcmp(k,"--cbuf-dev")) target=&o->pool;
        else if(!strcmp(k,"--program")) target=&o->program;
        else if(!strcmp(k,"--tcm")) target=&o->tcm;
        else if(!strcmp(k,"--w4")) target=&o->w4;
        else if(!strcmp(k,"--meta")) target=&o->meta;
        else if(!strcmp(k,"--aux")) target=&o->aux;
        else if(!strcmp(k,"--two-stage-fp16")) target=&o->fp16;
        else if(!strcmp(k,"--drafts")) target=&o->drafts;
        else if(!strcmp(k,"--official-mtp-dir")) target=&o->official_dir;
        else if(!strcmp(k,"--telemetry-json")) target=&o->telemetry_json;
        else if(!strcmp(k,"--prompt-tokens")) target=&o->prompt_tokens;
        else if(!strcmp(k,"--input")) target=&o->input;
        if(target) {*target=v;continue;}
        if(!strcmp(k,"--prefill-chunk")){
            if(g44_prefill_option(v,&o->prefill_chunk)) return -1;
            continue;
        }
        if(!strcmp(k,"--mtp-mode")){
            if(mtp_policy_parse(v,&o->mtp_mode)) return -1;
            continue;
        }
        if(!strcmp(k,"--draft")){ if(draft_parse(v,&o->draft)) return -1; continue; }
        if(!strcmp(k,"--freq-mhz")){
            char *end;
            o->mhz=strtod(v,&end);
            if(end==v || *end || !(o->mhz>=1 && o->mhz<=2000)) return -1;
            continue;
        }
        uint64_t val;
        if(number(v,&val) || val>UINT32_MAX) return -1;
        if(!strcmp(k,"--mtp") && val>=1 && val<=4) o->mtp=(unsigned)val;
        else if(!strcmp(k,"--p5m2-build")) o->p5m2_build=(uint32_t)val;
        else if(!strcmp(k,"--token")) o->token=(uint32_t)val;
        else if(!strcmp(k,"--steps")) o->steps=(uint32_t)val;
        else if(!strcmp(k,"--timeout-cycles") && val) o->timeout_cycles=(uint32_t)val;
        else if(!strcmp(k,"--poll-limit") && val) o->poll_limit=(uint32_t)val;
        else return -1;
    }
    if(o->cap_probe) return 0;
    return (!o->program || !o->tcm || !o->w4 || !o->meta || !o->aux || !o->bond ||
            !o->steps || o->token>=G3_VOCAB || (o->input && (o->drafts || o->prompt_tokens || o->steps!=1)))?-1:0;
}

static int board_prefill(struct g44_board *board,struct mtp_plans *plans,
                         struct official *official,const char *path,unsigned maximum,uint32_t history[2048],size_t *used)
{
    FILE *f=fopen(path,"r");
    if(!f) return -1;
    unsigned count=0;
    int status;
    char field[64];
    while((status=fscanf(f,"%63s",field))==1){
        uint64_t id;
        if(number(field,&id) || id>=G3_VOCAB || count>=board->max_ctx || count>=2048){
            fclose(f);
            return -1;
        }
        history[count++]=(uint32_t)id;
    }
    const int bad=ferror(f);
    if(fclose(f) || bad || status!=EOF || !count || count>=board->max_ctx) return -1;
    unsigned starts=0;
    for(unsigned pos=0;pos<count;){
        const unsigned slots=g44_prefill_slots(maximum,count-pos);
        struct g44_mail mail;
        uint32_t next;
        if(interrupted || (official->enabled?
           official_prefill(official,history+pos,slots,&next,&mail):
           g44_prefill(board,plans->by_m[slots],history+pos,&next,&mail))) return -1;
        pos+=slots;
        starts++;
    }
    *used=count;
    printf("prefill_chunk=%u prefill_tokens=%u prefill_starts=%u prefill_next_token_id=%u\n",
           maximum,count,starts,board->next);
    return 0;
}

int main(int argc,char **argv)
{
    struct options o;
    if(args(argc,argv,&o)){
        fputs("usage: gen3-board --probe [--uio /dev/uio1]\n"
              "       gen3-board --bond-uio DEVICE --program G3MC --tcm TCM --w4 W4 --meta META --aux AUX\n"
              "       [--cbuf-dev DEVICE | --pool-uio DEVICE] [--token ID --steps N] [--drafts FILE]\n"
              "       [--prompt-tokens FILE --prefill-chunk auto|1|2|4]\n"
              "       [--mtp 1|2|3|4] [--draft auto|ngram|mtp|off] [--p5m2-build ID] [--official-mtp-dir DIRECTORY]\n"
              "       [--two-stage-fp16 FILE] [--freq-mhz MHZ] [--reset-counters] [--input HIDDEN]\n",stderr);
        return 2;
    }
    struct sigaction stopping={0};
    stopping.sa_handler=stop;
    sigemptyset(&stopping.sa_mask);
    if(sigaction(SIGINT,&stopping,NULL) || sigaction(SIGTERM,&stopping,NULL)) return 2;
    struct linux_io io={.control={.fd=-1},.pool={.fd=-1},.bond={.fd=-1},
        .raw_input=(unsigned)(o.input!=NULL),.input_file=o.input,
        .cached=!o.pool || strncmp(o.pool,"/dev/uio",8)!=0};
    struct g44_board board;
    struct g3_program program;
    struct mtp_plans plans={0};
    struct official official={0};
    struct g44_span regions[G44_REGIONS]={{0,0}};
    struct g44_io api={&io,read_reg,write_reg,wait_poll,stage};
    uint8_t raw[16384],tcm[16384];
    size_t bytes, tcm_size;
    FILE *drafts=NULL,*json=NULL;
    int result=1;
    if(open_map(&io.control,o.uio,0) || io.control.address!=BOARD_BASE || io.control.size<G44_CONTROL_BYTES ||
       read_reg(&io,G44_MAGIC)!=G3_MAGIC || read_reg(&io,G44_VERSION)!=G44_ABI){
        fputs("Gen3 v3.2 control UIO identity check failed\n",stderr);
        goto out;
    }
    const uint32_t caps=read_reg(&io,G44_CAPS);
    const unsigned active_m=effective_mtp(&o,caps,read_reg(&io,G44_BUILD));
    const int use_official=signed_official(&o,&io,active_m);
    const unsigned prefill=o.prompt_tokens?g44_prefill_limit(o.prefill_chunk,caps):1;
    const unsigned plan_m=prefill>active_m?prefill:active_m;
    if(!o.cap_probe && !o.drafts)
        o.draft=select_draft(active_m,o.draft,use_official);
    if(!o.cap_probe && o.pool==NULL){
        uint8_t header[64];
        if(aux_header(o.aux,header)) goto out;
        o.pool=le32(header+16)==2048 ? VALENCE_CBUF_HIGH_PATH : VALENCE_CBUF_DEV_PATH;
        io.cached=1;
    }
    printf("MAGIC=0x%08x ABI=0x%08x CAP_FLAGS=0x%08" PRIx32 " BUILD=0x%08" PRIx32 "\n",
           G3_MAGIC,G44_ABI,caps,read_reg(&io,G44_BUILD));
    if(o.cap_probe) {result=0;goto out;}
    if((read_reg(&io,G44_STATUS)&(G44_IDLE|G44_RUNNING|G44_ALL_B))!=(G44_IDLE|G44_ALL_B) ||
       read_file(o.program,raw,sizeof(raw),&bytes) || g44_parse(&program,raw,bytes,caps) ||
       (o.mtp_mode==MTP_OFF && program.m!=1) ||
       (!!(program.flags&2u)!=!!o.fp16) || ((active_m>1 || o.mtp || o.prompt_tokens) ? program.m!=1 : ((program.m>1)!=!!o.drafts)) ||
       load_mtp_plans(&plans,&program,o.program,plan_m,caps) ||
       read_file(o.tcm,tcm,sizeof(tcm),&tcm_size) || tcm_size!=sizeof(tcm) ||
       le32(tcm+0x3b00)!=0x32424e47 || le32(tcm+0x3b04)!=BOARD_BASE ||
       le32(tcm+0x3b08)!=BOARD_BASE+G44_CTRL || le32(tcm+0x3b0c)!=BOARD_BASE+G44_STATUS ||
       le32(tcm+0x3b10)!=BOARD_BASE+G44_CTRL || le32(tcm+0x3b14)!=BOARD_BASE+G44_MBX ||
       le32(tcm+0x3b18)!=G44_ABI) {
        fputs("program, Binding, hardware capability or step mode mismatch\n",stderr);
        goto out;
    }
    if(open_map(&io.pool,o.pool,io.cached) || open_map(&io.bond,o.bond,0) ||
       io.bond.size<0x100000 || (io.bond.address<io.control.address+io.control.size &&
        io.control.address<io.bond.address+io.bond.size) ||
       (io.pool.address<io.control.address+io.control.size &&
        io.control.address<io.pool.address+io.pool.size) ||
       (io.bond.address<io.pool.address+io.pool.size && io.pool.address<io.bond.address+io.bond.size) ||
       arrange(&io,&o,regions) || validate_weights(&io,&program) ||
       g44_open(&board,&api,regions,io.hidden,io.max_ctx,o.timeout_cycles,o.poll_limit,o.token)) {
        fputs("physical pool, Bond UIO, auxiliary directory or matrix span check failed\n",stderr);
        goto out;
    }
    board.ledger=&io.ledger;
    board.clock_ns=monotonic_ns;
    if(use_official && official_open(&official,&io,&board,&o,&plans,plan_m)){
        if(o.draft==DRAFT_MTP){
            fputs("Signed P5-M2 official MTP assets or cbuf allocation are invalid.\n",stderr);
            goto out;
        }
        fputs("Official MTP assets or cbuf allocation are unavailable. Using the C47B path.\n",stderr);
    }
    if(o.drafts && !(drafts=fopen(o.drafts,"r"))) goto out;
    const uint32_t need=63u|((program.flags&1u)?1u<<11:0)|((program.flags&2u)?1u<<6:0)|
                          ((program.flags&4u)||plan_m>1?G44_CAP_MTP:0);
    /* Keep the loaded §9 binding in sync with the selected §5 image. */
    for(unsigned i=0;i<4;i++){
        tcm[0x3b1c+i]=(uint8_t)(need>>(8*i));
        tcm[0x3b20+i]=(uint8_t)(g49_timeout(o.timeout_cycles,0,1)>>(8*i));
    }
    if(g44_load_tcm(&board,tcm,sizeof(tcm))) goto out;
    if(o.reset_counters) write_reg(&io,G44_CTRL,G44_RESET);
    if(o.telemetry_json && !(json=fopen(o.telemetry_json,"a"))){
        perror(o.telemetry_json);
        goto out;
    }
    uint32_t history[2048];
    size_t used=0;
    const uint64_t prefill_start=monotonic_ns();
    if(o.prompt_tokens && board_prefill(&board,&plans,&official,o.prompt_tokens,prefill,history,&used)){
        fputs("Prompt prefill failed (parse, context or hardware).\n",stderr);
        goto out;
    }
    const double prefill_ms=o.prompt_tokens?(monotonic_ns()-prefill_start)/1e6:0;
    uint64_t single_cycles=0,batch_cycles=0,batch_tokens=0;
    int pause_ngram=0;
    for(uint32_t i=0;i<o.steps;i++){
        const struct g49_ledger before_round=io.ledger;
        uint32_t draft[3],tokens[4];
        unsigned count=program.m-1,delivered,replays=0;
        const uint32_t seed=board.next;
        struct g44_mail mail;
        int step_result;
        if(official.enabled){
            const uint64_t before=official.cycles;
            step_result=official_decode(&official,seed,tokens,&delivered,&mail);
            if(!step_result){
                count=(unsigned)official.last_spec;
                mail.cycles=official.cycles-before;
            }
        }else if(active_m>1){
            const unsigned room=board.max_ctx-board.position;
            const unsigned request=room<active_m?room:active_m;
            count=0;
            if(request>1 && o.drafts){
                count=request-1;
                for(unsigned j=0;j<count;j++)
                    if(fscanf(drafts,"%" SCNu32,&draft[j])!=1 || draft[j]>=G3_VOCAB) goto out;
            }else if(request>1 && !pause_ngram){
                count=draft_ngram(history,used,seed,draft,request-1);
            }
            step_result=g44_optimistic(&board,plans.by_m,draft,count,tokens,&delivered,&replays,&mail);
        }else{
            for(unsigned j=0;j<count;j++)
                if(fscanf(drafts,"%" SCNu32,&draft[j])!=1 || draft[j]>=G3_VOCAB) goto out;
            step_result=g44_step(&board,&program,draft,count,tokens,&delivered,&mail);
        }
        if(step_result){
            fprintf(stderr,"decode failed at position %" PRIu32 ", status=0x%08" PRIx32
                    " error=%" PRIu32 "\n",board.position,read_reg(&io,G44_STATUS),read_reg(&io,G44_ERROR));
            goto out;
        }
        for(unsigned j=0;j<delivered;j++) printf("token_id=%" PRIu32 "\n",tokens[j]);
        if(active_m>1){
            if(!count) single_cycles=mail.cycles;
            else if(!official.enabled && !o.drafts && o.draft==DRAFT_AUTO && o.mtp_mode==MTP_AUTO){
                batch_cycles+=mail.cycles;
                batch_tokens+=delivered;
                if(single_cycles && batch_cycles/batch_tokens>single_cycles) pause_ngram=1;
            }
            if(used+delivered>sizeof(history)/sizeof(*history)) used=0;
            history[used++]=seed;
            for(unsigned j=1;j<delivered;j++) history[used++]=tokens[j-1];
            printf("mtp_m=%u mtp_accepted=%u mtp_replays=%u%s\n",count+1,delivered,replays,
                   official.enabled?" mtp_draft=mtp":"");
        }
        show(&mail,o.mhz,&io.ledger,&before_round);
    }
    result=report_json(json,&io,prefill_ms,official.control.switches,board.position,o.mhz)?1:0;
out:
    if(json && fclose(json)) result=1;
    if(drafts) fclose(drafts);
    close_map(&io.bond);
    close_map(&io.pool);
    close_map(&io.control);
    return result;
}
