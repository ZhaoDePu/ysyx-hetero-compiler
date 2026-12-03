/* Golden adversarial stream for G15D, plus cases requiring the hidden clip flag. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int64_t c29_load_s48(const uint8_t p[6]);
void c29_store_s48(uint8_t p[6],int64_t x);
int64_t c29_acc_s48(int64_t at,int64_t term,int clipped);
int64_t c29_scale_s48(int dot,int mant,int distance,int *clip);
void c29_reduce(const uint8_t *partials,const uint8_t *clamps,unsigned groups,float expected[32]);

static int write_file(const char *path,const void *data,size_t length)
{
    FILE *s=fopen(path,"wb");
    if (!s)
        return 0;
    int ok=fwrite(data,1,length,s)==length;
    return fclose(s)==0 && ok;
}

int main(int argc,char **argv)
{
    const int64_t hi=INT64_C(140737488355327), lo=-INT64_C(140737488355328);
    int clip=0;
    assert(c29_scale_s48(1,1,-48,&clip)==hi && clip==1);
    assert(c29_acc_s48(-1,hi,clip)==hi);
    assert(c29_acc_s48(c29_acc_s48(-1,hi,0),-hi,0)==-1);
    assert(c29_acc_s48(c29_acc_s48(-1,hi,1),-hi,0)==0);
    assert(c29_scale_s48(-1,1,-48,&clip)==lo && clip==1);
    assert(c29_acc_s48(1,lo,clip)==lo);
    assert(c29_acc_s48(c29_acc_s48(1,lo,0),hi,0)==0);
    assert(c29_acc_s48(c29_acc_s48(1,lo,1),hi,0)==-1);
    assert(c29_scale_s48(1,1,1,&clip)==1 && clip==0);
    assert(c29_scale_s48(-1,1,1,&clip)==-1 && clip==0);
    assert(c29_scale_s48(0,32767,-202,&clip)==0 && clip==0);
    assert(c29_scale_s48(-1,1,-47,&clip)==lo && clip==0);
    assert(c29_scale_s48(1,1,-47,&clip)==hi && clip==1);

    const int64_t cases[13][4]={
        {hi,1,-hi,0},
        {lo,-1,hi,1},
        {-1,hi,-hi,0},
        {1,lo,hi,0},
        {hi,hi,-hi,-hi},
        {lo,lo,hi,hi},
        {hi,0,0,0},
        {lo,0,0,0},
        {33554434,0,0,0}, /* RNE exactly halfway, even lower significand */
        {-33554438,0,0,0}, /* RNE exactly halfway, even upper significand */
        {0,0,0,0},
        {1,-1,-65536,65535},
        {lo,hi,0,0}
    };
    static uint8_t input[4][32][6];
    for (unsigned g=0;g<4;++g)
        for (unsigned j=0;j<32;++j) {
            const int64_t value=cases[j%13][g];
            c29_store_s48(input[g][j],value);
            assert(c29_load_s48(input[g][j])==value);
        }
    float expected[32];
    c29_reduce(&input[0][0][0],NULL,4,expected);
    assert(expected[0]==0 && expected[1]==0 && expected[2]==-0x1p-16f && expected[3]==0);
    assert(expected[4]==-32768.0f && expected[5]==32768.0f);
    assert(expected[8]==512.0f && expected[9]==-0x1.000004p+9f);
    assert(expected[10]==0 && expected[11]==-0x1p-16f && expected[12]==-0x1p-16f);
    if(argc!=3 || !write_file(argv[1],input,sizeof input) || !write_file(argv[2],expected,sizeof expected))
        return 2;
    puts("C29_SC_EDGE_PASS includes both lost-clip ambiguity proofs and 32 packed lanes");
    return 0;
}
