#include "host.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

struct mock {
    uint16_t epoch;
    unsigned starts, pending, shadow, visible;
    int inject, cancel_count;
    struct g3_reply reply;
};

static int start(void *raw,const void *image,size_t len,const uint32_t *input,unsigned m,
                 unsigned shadow,uint16_t *epoch)
{
    struct mock *f=raw;
    const uint8_t *b=image;
    assert(len>96 && m>=1 && m<=4 && !f->pending && shadow!=f->visible);
    f->pending=1; f->shadow=shadow;
    f->starts++; *epoch=++f->epoch;
    f->reply.epoch=*epoch;
    /* Barrier is the last description, before the tensor table. */
    unsigned words=(unsigned)b[8]|(unsigned)b[9]<<8;
    f->reply.prefix=b[64+32*(words-1)+7]>>4;
    f->reply.fault=(uint8_t)(f->inject==1);
    f->reply.writes_drained=(uint8_t)(f->inject!=2);
    if(f->inject==3) f->reply.epoch--;
    for(unsigned i=0;i<m;i++) f->reply.token[i]=input[i]+1;
    return 0;
}
static int finish(void *raw,struct g3_reply *reply)
{
    struct mock *f=raw;
    assert(f->pending);
    *reply=f->reply;
    f->pending=0;
    return 0;
}
static int cancel(void *raw)
{
    struct mock *f=raw;
    f->pending=0; f->cancel_count++;
    return 0;
}

static size_t load(const char *name,uint8_t *b)
{
    FILE *fp=fopen(name,"rb");
    assert(fp);
    size_t n=fread(b,1,G3_MAX_IMAGE,fp);
    assert(!ferror(fp) && feof(fp) && !fclose(fp));
    return n;
}

int main(int argc,char **argv)
{
    assert(argc==5);
    const uint32_t caps=4095;
    for(unsigned m=1;m<=4;m++){
        struct mock f={0};
        struct g3_program p;
        struct g3_session s;
        struct g3_transport b={&f,start,finish,cancel};
        uint8_t image[G3_MAX_IMAGE];
        uint32_t draft[3]={101,102,103}, out[4];
        unsigned count;
        const size_t len=load(argv[m],image);
        assert(!g3_parse(&p,image,len,caps) && p.m==m);
        assert(g3_parse(&p,image,len,caps&~2048u)==-1);
        assert(!g3_open(&s,G3_MAGIC,G3_ABI,caps,100));
        assert(!g3_decode(&s,&p,&b,draft,m-1,out,&count));
        assert(count==m && out[count-1]==100+m && s.context_tokens==m);
        assert(f.starts==(m==1?1u:2u));
        f.visible=s.visible_bank;
        for(unsigned i=0;i<3;i++) draft[i]=900+i;
        assert(!g3_decode(&s,&p,&b,draft,m-1,out,&count));
        assert(count==1 && out[0]==101+m && s.context_tokens==m+1);
        f.visible=s.visible_bank;
        for(int fail=1;fail<=3;fail++){
            f.inject=fail;
            assert(g3_decode(&s,&p,&b,draft,m-1,out,&count)==-1);
            assert(count==0 && s.visible_bank==f.visible && s.context_tokens==m+1);
        }
        assert(f.cancel_count==3);
        printf("C99 M=%u accept/reject, missing B, stale epoch and fault rollback PASS\n",m);
    }
    return 0;
}
