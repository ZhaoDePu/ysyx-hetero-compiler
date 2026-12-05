#define _POSIX_C_SOURCE 200809L
#include "../../runtime/gen3_chat/bpe.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int nibble(unsigned char c)
{
    if(c>='0' && c<='9') return c-'0';
    if(c>='a' && c<='f') return c-'a'+10;
    return -1;
}
static int hexout(void *unused,const uint8_t *s,size_t n)
{
    (void)unused;
    for(size_t i=0;i<n;i++) if(printf("%02x",s[i])<0) return -1;
    return 0;
}
static int complete(void *ctx,const uint8_t *s,size_t n)
{
    size_t *count=ctx;
    if(n!=3 || !chat_utf8_valid(s,n)) return -1;
    (*count)++;
    return 0;
}

static int split_utf8(void)
{
    static const uint8_t samples[]={0xe4,0xbd,0xa0,0xf0,0x9f};
    struct chat_utf8 state={0};
    size_t count=0;
    for(size_t i=0;i<sizeof(samples);i++)
        if(chat_utf8_feed(&state,samples+i,1,complete,&count) || count!=(i>=2)) return -1;
    if(chat_utf8_finish(&state,complete,&count) || count!=2 || state.used) return -1;
    return 0;
}

int main(int argc,char **argv)
{
    struct chat_bpe b;
    if(argc!=2 || split_utf8() || chat_bpe_open(&b,argv[1])) return 2;
    char *line=NULL;
    size_t allocated=0;
    ssize_t len;
    int rc=0;
    while((len=getline(&line,&allocated,stdin))>=0){
        if(len && line[len-1]=='\n') line[--len]=0;
        uint32_t tokens[8192];
        size_t count=0;
        if(len>1 && (line[0]=='D' || line[0]=='S')){
            char *cur=line+1;
            while(*cur){
                char *end;
                unsigned long word=strtoul(cur,&end,10);
                if(cur==end || word>=CHAT_VOCAB || count==8192){ rc=1;break; }
                tokens[count++]=(uint32_t)word;
                cur=end;
                if(*cur==',') cur++;
            }
        }else{
            if(len<1 || (len-1)%2 || len>16385){ rc=1;break; }
            size_t n=(size_t)(len-1)/2;
            uint8_t text[8192];
            for(size_t i=0;i<n;i++){
                const int hi=nibble(line[1+2*i]),lo=nibble(line[2+2*i]);
                if(hi<0 || lo<0){ rc=1;break; }
                text[i]=(uint8_t)(hi*16+lo);
            }
            if(rc || chat_bpe_encode(&b,text,n,line[0]=='A',tokens,8192,&count)){ rc=1;break; }
        }
        struct chat_utf8 state={0};
        for(size_t i=0;i<count;i++) printf("%s%u",i?",":"",tokens[i]);
        printf("\t");
        for(size_t i=0;i<count;i++){
            if(line[0]=='S' && chat_bpe_special(&b,tokens[i])) continue;
            size_t bytes;
            const uint8_t *p=chat_bpe_token(&b,tokens[i],&bytes);
            if(!p || chat_utf8_feed(&state,p,bytes,hexout,NULL)){ rc=1;break; }
        }
        if(rc || chat_utf8_finish(&state,hexout,NULL)){ rc=1;break; }
        puts("");
    }
    free(line);
    chat_bpe_close(&b);
    return rc;
}
