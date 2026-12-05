#define _POSIX_C_SOURCE 200809L
#include "bpe.h"

#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "unicode_data.h"

#define COUNT(a) (sizeof(a)/sizeof((a)[0]))
enum { LETTER=1, MARK=2, NUMBER=4, SPACE=8 };

static uint32_t u32(const uint8_t *p)
{
    return p[0] | (uint32_t)p[1]<<8 | (uint32_t)p[2]<<16 | (uint32_t)p[3]<<24;
}

int chat_bpe_open(struct chat_bpe *t, const char *path)
{
    struct stat st;
    memset(t,0,sizeof(*t));
    int fd=open(path,O_RDONLY|O_CLOEXEC);
    if(fd<0) return -1;
    if(fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size<24 || st.st_size>16*1024*1024){
        close(fd);
        return -1;
    }
    const size_t n=(size_t)st.st_size;
    const uint8_t *m=mmap(NULL,n,PROT_READ,MAP_PRIVATE,fd,0);
    close(fd);
    if(m==MAP_FAILED) return -1;
    t->map=m;
    t->mapped=n;
    t->added_count=u32(m+12);
    t->merge_count=u32(m+16);
    const uint32_t bytes=u32(m+20);
    if(memcmp(m,"Q35BPE1\0",8) || u32(m+8)!=CHAT_VOCAB ||
       t->added_count!=26 || t->merge_count!=247587 ||
       n!=24u+1024u+8u*t->added_count+4u*(CHAT_VOCAB+1)+16u*t->merge_count+(uint64_t)bytes)
        goto bad;
    t->base=m+24;
    t->added=t->base+1024;
    t->offsets=t->added+8*t->added_count;
    t->merges=t->offsets+4*(CHAT_VOCAB+1);
    t->data=t->merges+16*t->merge_count;
    uint32_t previous=0;
    for(uint32_t i=0;i<=CHAT_VOCAB;i++){
        const uint32_t v=u32(t->offsets+4*i);
        if(v<previous || v>bytes || (!i && v)) goto bad;
        previous=v;
    }
    if(previous!=bytes) goto bad;
    for(unsigned i=0;i<256;i++){
        size_t len;
        const uint8_t *b=chat_bpe_token(t,u32(t->base+4*i),&len);
        if(!b || len!=1 || *b!=i) goto bad;
    }
    for(uint32_t i=0;i<t->added_count;i++){
        size_t len;
        const uint8_t *b=chat_bpe_token(t,u32(t->added+8*i),&len);
        if(!b || !len || u32(t->added+8*i)!=CHAT_EOS+i ||
           u32(t->added+8*i+4)!=(i<14u))
            goto bad;
        if(i<3){
            const char *expected=i==0?"<|endoftext|>":i==1?"<|im_start|>":"<|im_end|>";
            if(len!=strlen(expected) || memcmp(b,expected,len)) goto bad;
        }
    }
    return 0;
bad:
    chat_bpe_close(t);
    return -1;
}

void chat_bpe_close(struct chat_bpe *t)
{
    if(t->map) munmap((void *)t->map,t->mapped);
    memset(t,0,sizeof(*t));
}

const uint8_t *chat_bpe_token(const struct chat_bpe *t,uint32_t id,size_t *n)
{
    *n=0;
    if(id>=CHAT_VOCAB) return NULL;
    const uint32_t off=u32(t->offsets+4*id);
    *n=u32(t->offsets+4*(id+1))-off;
    return t->data+off;
}

int chat_bpe_special(const struct chat_bpe *t,uint32_t id)
{
    return id>=CHAT_EOS && id-CHAT_EOS<t->added_count && u32(t->added+8*(id-CHAT_EOS)+4);
}

/* Return bytes consumed, 0 for incomplete, and -1 for invalid UTF-8. */
static int rune(const uint8_t *s,size_t n,uint32_t *cp)
{
    if(!n) return 0;
    if(s[0]<0x80){ *cp=s[0]; return 1; }
    const uint8_t lead=s[0];
    if(lead<0xc2 || lead>0xf4) return -1;
    const unsigned width=lead<0xe0?2u:lead<0xf0?3u:4u;
    uint32_t v=lead&(0x7fu>>width);
    for(unsigned i=1;i<width;i++){
        if(i>=n) return 0;
        const uint8_t b=s[i];
        if((b&0xc0)!=0x80 ||
           (i==1 && ((lead==0xe0 && b<0xa0)||(lead==0xed && b>=0xa0)||
                     (lead==0xf0 && b<0x90)||(lead==0xf4 && b>=0x90)))) return -1;
        v=(v<<6)|(b&63u);
    }
    *cp=v;
    return (int)width;
}

int chat_utf8_valid(const uint8_t *s,size_t n)
{
    while(n){
        uint32_t cp;
        const int k=rune(s,n,&cp);
        if(k<=0) return 0;
        n-=(size_t)k;
        s+=k;
    }
    return 1;
}

static int replacement(chat_emit emit,void *ctx)
{
    static const uint8_t bytes[]={0xef,0xbf,0xbd};
    return emit(ctx,bytes,sizeof(bytes));
}

int chat_utf8_feed(struct chat_utf8 *d,const uint8_t *s,size_t n,chat_emit emit,void *ctx)
{
    for(size_t i=0;i<n;i++){
        uint32_t cp;
        d->pending[d->used++]=s[i];
        const int k=rune(d->pending,d->used,&cp);
        if(!k) continue;
        if(k<0){
            const int retry=d->used>1;
            d->used=0;
            if(replacement(emit,ctx)) return -1;
            if(retry) i--;
            continue;
        }
        if(emit(ctx,d->pending,d->used)) return -1;
        d->used=0;
    }
    return 0;
}

int chat_utf8_finish(struct chat_utf8 *d,chat_emit emit,void *ctx)
{
    if(!d->used) return 0;
    d->used=0;
    return replacement(emit,ctx);
}

static unsigned category(uint32_t cp)
{
    size_t l=0,r=COUNT(classes);
    while(l<r){
        const size_t m=l+(r-l)/2;
        if(classes[m][0]<=cp) l=m+1;
        else r=m;
    }
    return l?classes[l-1][1]:0;
}

static size_t lookup(size_t n,size_t stride,const uint32_t table[][stride],uint32_t k)
{
    size_t l=0,r=n;
    while(l<r){
        const size_t m=l+(r-l)/2;
        if(table[m][0]<k) l=m+1;
        else r=m;
    }
    return l;
}

static unsigned ccc(uint32_t c)
{
    const size_t i=lookup(COUNT(combining),2,combining,c);
    return i<COUNT(combining) && combining[i][0]==c ? combining[i][1]:0;
}

static int decompose(uint32_t cp,uint32_t *out,size_t *n,size_t cap)
{
    if(cp>=0xac00 && cp<=0xd7a3){
        const uint32_t q=cp-0xac00;
        if(cap-*n<3) return -1;
        out[(*n)++]=0x1100+q/588;
        out[(*n)++]=0x1161+q%588/28;
        if(q%28) out[(*n)++]=0x11a7+q%28;
        return 0;
    }
    const size_t i=lookup(COUNT(decomposition),3,decomposition,cp);
    if(i<COUNT(decomposition) && decomposition[i][0]==cp){
        if(decompose(decomposition[i][1],out,n,cap)) return -1;
        return decomposition[i][2]?decompose(decomposition[i][2],out,n,cap):0;
    }
    if(*n==cap) return -1;
    out[(*n)++]=cp;
    return 0;
}

static uint32_t compose(uint32_t a,uint32_t b)
{
    if(a>=0x1100 && a<=0x1112 && b>=0x1161 && b<=0x1175)
        return 0xac00+(a-0x1100)*588+(b-0x1161)*28;
    if(a>=0xac00 && a<=0xd7a3 && (a-0xac00)%28==0 && b>0x11a7 && b<=0x11c2)
        return a+b-0x11a7;
    size_t l=0,r=COUNT(composition);
    while(l<r){
        const size_t m=l+(r-l)/2;
        if(composition[m][0]<a || (composition[m][0]==a && composition[m][1]<b)) l=m+1;
        else r=m;
    }
    return l<COUNT(composition) && composition[l][0]==a && composition[l][1]==b ? composition[l][2]:0;
}

static size_t nfc(uint32_t *s,size_t n)
{
    for(size_t i=1;i<n;i++){
        const uint32_t cp=s[i];
        const unsigned cc=ccc(cp);
        if(!cc) continue;
        size_t j=i;
        while(j && ccc(s[j-1])>cc){ s[j]=s[j-1]; j--; }
        s[j]=cp;
    }
    size_t w=0,starter=0;
    unsigned previous=0;
    for(size_t i=0;i<n;i++){
        const unsigned cc=ccc(s[i]);
        const uint32_t c=w && (previous<cc || !previous)?compose(s[starter],s[i]):0;
        if(c) s[starter]=c;
        else{
            if(!cc) starter=w;
            s[w++]=s[i];
            previous=cc;
        }
    }
    return w;
}

static int newline(uint32_t c) { return c=='\n' || c=='\r'; }

static unsigned folded(uint32_t c)
{
    if(c>='A' && c<='Z') return c+32;
    return c==0x17f?'s':c;
}

static size_t split(const uint32_t *s,size_t n)
{
    if(n>=2 && *s=='\''){
        const unsigned a=folded(s[1]), b=n>=3?folded(s[2]):0;
        if(a=='s'||a=='t'||a=='m'||a=='d') return 2;
        if((a=='r'&&b=='e')||(a=='v'&&b=='e')||(a=='l'&&b=='l')) return 3;
    }
    const unsigned kind=category(*s);
    size_t prefix=!(kind&(LETTER|NUMBER)) && !newline(*s);
    size_t i=prefix;
    while(i<n && (category(s[i])&(LETTER|MARK))) i++;
    if(i>prefix) return i;
    if((kind&MARK) && prefix) return 1;
    if(kind&NUMBER) return 1;
    prefix=*s==' ';
    i=prefix;
    while(i<n && !(category(s[i])&(SPACE|LETTER|MARK|NUMBER))) i++;
    if(i>prefix){
        while(i<n && newline(s[i])) i++;
        return i;
    }
    size_t last_line=0;
    for(i=0;i<n && (category(s[i])&SPACE);i++)
        if(newline(s[i])) last_line=i+1;
    if(last_line) return last_line;
    return i>1 && i<n ? i-1 : i?i:1;
}

static unsigned encode_cp(uint32_t c,uint8_t b[4])
{
    if(c<0x80){ b[0]=(uint8_t)c;return 1; }
    const unsigned n=c<0x800?2u:c<0x10000?3u:4u;
    for(unsigned i=n-1;i;i--){ b[i]=(uint8_t)(0x80|(c&63));c>>=6; }
    b[0]=(uint8_t)((0xffu<<(8-n))|c);
    return n;
}

static const uint8_t *merge(const struct chat_bpe *t,uint32_t a,uint32_t b)
{
    size_t l=0,r=t->merge_count;
    while(l<r){
        const size_t m=l+(r-l)/2;
        const uint8_t *row=t->merges+16*m;
        if(u32(row)<a || (u32(row)==a && u32(row+4)<b)) l=m+1;
        else r=m;
    }
    const uint8_t *row=t->merges+16*l;
    return l<t->merge_count && u32(row)==a && u32(row+4)==b ? row:NULL;
}

static int piece(const struct chat_bpe *t,const uint32_t *s,size_t n,uint32_t *ids,
                 uint32_t *out,size_t cap,size_t *used)
{
    size_t count=0;
    for(size_t i=0;i<n;i++){
        uint8_t raw[4];
        const unsigned k=encode_cp(s[i],raw);
        for(unsigned j=0;j<k;j++) ids[count++]=u32(t->base+4*raw[j]);
    }
    while(count>1){
        const uint8_t *best=NULL;
        size_t at=0;
        for(size_t i=0;i+1<count;i++){
            const uint8_t *row=merge(t,ids[i],ids[i+1]);
            if(row && (!best || u32(row+8)<u32(best+8))){ best=row;at=i; }
        }
        if(!best) break;
        ids[at]=u32(best+12);
        if(ids[at]>=CHAT_EOS) return -1;
        count--;
        memmove(ids+at+1,ids+at+2,(count-at-1)*sizeof(*ids));
    }
    if(count>cap-*used) return 1;
    memcpy(out+*used,ids,count*sizeof(*ids));
    *used+=count;
    return 0;
}

static size_t added_at(const struct chat_bpe *t,const uint8_t *s,size_t n,uint32_t *id)
{
    size_t longest=0;
    if(!n || *s!='<') return 0;
    for(uint32_t i=0;i<t->added_count;i++){
        size_t len;
        const uint32_t candidate=u32(t->added+8*i);
        const uint8_t *v=chat_bpe_token(t,candidate,&len);
        if(v && len>longest && len<=n && !memcmp(v,s,len)){ longest=len; *id=candidate; }
    }
    return longest;
}

int chat_bpe_encode(const struct chat_bpe *t,const uint8_t *s,size_t n,int allow_added,
                    uint32_t *out,size_t cap,size_t *used)
{
    *used=0;
    if(n>65536 || !chat_utf8_valid(s,n)) return -1;
    if(!n) return 0;
    uint32_t *work=malloc(4*n*5*sizeof(*work));
    if(!work) return -1;
    const size_t rune_cap=4*n;
    uint32_t *ids=work+rune_cap;
    int rc=0;
    while(n && !rc){
        uint32_t id=0;
        const size_t special=allow_added?added_at(t,s,n,&id):0;
        if(special){
            if(*used==cap){ rc=1;break; }
            out[(*used)++]=id;
            s+=special;n-=special;
            continue;
        }
        size_t len=0;
        do{
            uint32_t cp;
            const int k=rune(s,n,&cp);
            if(decompose(cp,work,&len,rune_cap)){ rc=-1;break; }
            s+=k;n-=(size_t)k;
        }while(n && !(allow_added && added_at(t,s,n,&id)));
        len=nfc(work,len);
        for(size_t at=0;at<len && !rc;){
            const size_t k=split(work+at,len-at);
            rc=piece(t,work+at,k,ids,out,cap,used);
            at+=k;
        }
    }
    free(work);
    return rc;
}
