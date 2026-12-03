#define _POSIX_C_SOURCE 200809L
#include "stream_expand.h"
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
enum { DENSE=32768, NATIVE=65536, WINDOW=128 };
static uint8_t dense[DENSE],native[NATIVE];
static uint64_t ns(void)
{
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC,&value)) exit(2);
    return (uint64_t)value.tv_sec*1000000000u+(uint64_t)value.tv_nsec;
}
static int load(const char *p,void *dst,size_t size)
{
    FILE *f=fopen(p,"rb");
    if (!f) return 0;
    int ok=fread(dst,1,size,f)==size && fgetc(f)==EOF && !ferror(f);
    return !fclose(f)&&ok;
}
int main(int argc,char **argv)
{
    char *last;
    if(argc!=4 || !load(argv[1],dense,DENSE) || !load(argv[2],native,NATIVE)) return 2;
    unsigned long n=strtoul(argv[3],&last,10);
    if (!n || *last || n>1000000) return 2;
    uint8_t *from,*to;
    if (posix_memalign((void **)&from,64,DENSE*WINDOW) || posix_memalign((void **)&to,64,NATIVE*WINDOW)) return 2;
    for(size_t i=0;i<WINDOW;i++) memcpy(from+i*DENSE,dense,DENSE);
    uint64_t start=ns();
    for(unsigned long i=0;i<n;i++) c29_expand_lines(from+(i%WINDOW)*DENSE,to+(i%WINDOW)*NATIVE,DENSE/32);
    uint64_t elapsed=ns()-start;
    unsigned long checked=n>WINDOW?WINDOW:n;
    for(unsigned long i=0;i<checked;i++) if(memcmp(to+i*NATIVE,native,NATIVE)) return 1;
    printf("{\"elapsed_ns\":%" PRIu64 ",\"read_bytes\":%" PRIu64 ",\"write_bytes\":%" PRIu64 ",\"checked_blocks\":%lu}\n",
           elapsed,(uint64_t)n*DENSE,(uint64_t)n*NATIVE,checked);
    free(from);free(to);
    return 0;
}
