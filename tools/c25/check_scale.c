/* Directed C99 tests for bounds that normal checkpoint scales cannot hit. */
#include <stdint.h>
#include <stdio.h>
#include "scalemac.h"

int main(void)
{
    half_scale high={16384,80},one={16384,0},zero={0,40};
    int64_t limit=INT64_C(1)<<47;
    if (scale_term(0,high,high,0)!=0 || scale_term(1,high,zero,0)!=0 ||
        acc48(scale_term(1,high,high,0))!=limit-1 ||
        acc48(scale_term(-1,high,high,0))!=-limit ||
        scale_term(2,one,one,0)!=131072 ||
        scale_term(2,one,one,1)!=65536) return 1;
    puts("C99 Scale-MAC zero/overflow/Q16 checks PASS");
    return 0;
}
