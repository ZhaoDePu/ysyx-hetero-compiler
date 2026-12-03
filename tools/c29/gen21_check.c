#include "gen21.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc,char **argv)
{
    unsigned sticky,pow2,expected_sticky;
    int mant,dist,read;
    int32_t dot;
    int64_t acc,expected;
    unsigned count=0;
    FILE *f;
    if (argc!=2 || !(f=fopen(argv[1],"r"))) return 2;
    while ((read=fscanf(f,"%" SCNd64 " %" SCNd32 " %d %d %u %u %" SCNd64 " %u",
                        &acc,&dot,&mant,&dist,&pow2,&sticky,&expected,&expected_sticky))==8) {
        int64_t got=g21_mac(acc,dot,mant,dist,pow2,&sticky);
        if (got!=expected || sticky!=expected_sticky) {
            fprintf(stderr,"ScaleMAC vector %u mismatch\n",count);
            fclose(f);
            return 1;
        }
        ++count;
    }
    if (!count || read!=EOF || ferror(f)) return 2;
    fclose(f);
    printf("C29_GEN21_C_PASS mac_vectors=%u\n",count);
    return 0;
}
