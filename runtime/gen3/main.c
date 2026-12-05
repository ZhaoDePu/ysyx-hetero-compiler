/* Offline program admission shim. Physical transports implement host.h. */
#include "host.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc,char **argv)
{
    if(argc<3 || argc>4 || (argc==4 && strcmp(argv[3],"--two-stage-fp16")!=0)){
        fprintf(stderr,"usage: %s program.g3mc.bin CAP_FLAGS [--two-stage-fp16]\n",argv[0]);
        return 2;
    }
    char *end;
    errno=0;
    unsigned long value=strtoul(argv[2],&end,0);
    if(errno || end==argv[2] || *end || value>UINT32_MAX) return 2;
    uint8_t image[G3_MAX_IMAGE];
    FILE *f=fopen(argv[1],"rb");
    if(!f){perror("G3MC");return 2;}
    size_t n=fread(image,1,sizeof(image),f);
    int err=ferror(f)||!feof(f);
    if(fclose(f)) err=1;
    struct g3_program p;
    struct g3_session session;
    if(err || g3_open(&session,G3_MAGIC,G3_ABI,(uint32_t)value,0)
       || g3_parse(&p,image,n,(uint32_t)value) || (!!(p.flags&2u)!=(argc==4))){
        fprintf(stderr,"G3MC capability or format mismatch\n");
        return 1;
    }
    printf("ABI=0x%08x M=%u commands=%u bytes=%zu flags=0x%x (offline)\n",
           G3_ABI,p.m,p.commands,p.size,p.flags);
    return 0;
}
