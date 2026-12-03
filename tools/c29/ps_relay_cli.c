/* Read the four raw P2B Top-1 lines and print the winning token. */
#include "ps_relay.h"
#include <inttypes.h>
#include <stdio.h>
int main(int argc,char **argv)
{
    uint8_t raw[C29_CANDIDATE_BYTES];
    uint32_t id,score;
    FILE *in;
    if (argc!=2) return 2;
    in=fopen(argv[1],"rb");
    if (!in) return 2;
    if (fread(raw,1,sizeof(raw),in)!=sizeof(raw) || fgetc(in)!=EOF || ferror(in)) {
        fclose(in); return 2;
    }
    if (fclose(in) || c29_top1(raw,&id,&score)) return 1;
    printf("{\"token\":%" PRIu32 ",\"score_bits\":\"%08" PRIx32 "\"}\n",id,score);
    return 0;
}
