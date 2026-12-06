#ifndef GEN3_DRAFT_H
#define GEN3_DRAFT_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum draft_mode { DRAFT_AUTO, DRAFT_MTP, DRAFT_NGRAM, DRAFT_OFF };

static inline int draft_parse(const char *text,enum draft_mode *mode)
{
    static const char *const names[]={"auto","mtp","ngram","off"};
    for(unsigned i=0;i<4;i++)
        if(!strcmp(text,names[i])){ *mode=(enum draft_mode)i;return 0; }
    return -1;
}

/* Match the longest (up to four tokens) suffix of history + current against
 * an earlier subsequence. Use a disjoint continuation and the latest match. */
static inline unsigned draft_ngram(const uint32_t *history,size_t n,uint32_t current,
                                   uint32_t out[3],unsigned limit)
{
    if(!limit || limit>3) return 0;
    const unsigned longest=n>=3?4u:(unsigned)n+1;
    for(unsigned width=longest;width>=2;width--){
        for(size_t end=n;end>=width;end--){
            if(history[end-1]!=current || end==n ||
               memcmp(history+end-width,history+n-width+1,(width-1)*sizeof(*history))) continue;
            unsigned count=0;
            while(count<limit && end+count<n){
                const uint32_t token=history[end+count];
                if(token>=248044u) break; /* ChatML and reserved IDs are boundaries. */
                out[count++]=token;
            }
            if(count) return count;
        }
    }
    return 0;
}
#endif
