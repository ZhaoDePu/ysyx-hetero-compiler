#include "runner.h"
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

int c36_check_iomem(const char *path,uint64_t base,uint64_t last)
{
    FILE *file=fopen(path,"r");
    if(!file) return -1;
    char line[256], name[192];
    int visible=0, conflict=0;
    while(fgets(line,sizeof(line),file)) {
        uint64_t start,end;
        if(sscanf(line,"%" SCNx64 "-%" SCNx64 " : %191[^\r\n]",&start,&end,name)!=3 || end<start)
            continue;
        if(!strcmp(name,"System RAM") && end>start) visible=1;
        if(start<=last && end>=base && strcmp(name,"reserved")) conflict=1;
    }
    const int read_error=ferror(file);
    return fclose(file) || read_error || conflict || !visible ? -1:0;
}
