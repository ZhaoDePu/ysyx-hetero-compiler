#define _GNU_SOURCE
#define main board_program
#include "../../runtime/gen3_v32/linux.c"
#undef main

#include <assert.h>

int main(int argc,char **argv)
{
    assert(argc==6);
    uint8_t image[G3_MAX_IMAGE];
    uint32_t bond_words[16384];
    uint8_t *bond=(uint8_t *)bond_words;
    size_t bytes;
    struct g3_program plan;
    struct linux_io io={0};
    io.hidden=(unsigned)atoi(argv[1]);
    assert(io.hidden==1024 || io.hidden==2048);
    assert(!read_file(argv[2],image,sizeof(image),&bytes) && image[4]==2);
    assert(!g44_parse(&plan,image,bytes,0xcbf) && plan.m==4);
    assert(!file_size(argv[3],&io.size[G44_W4]) && !file_size(argv[4],&io.size[G44_META]));
    const size_t at=(io.size[G44_W4]+4095)&~(size_t)4095;
    const size_t span=at+io.size[G44_META];
    void *map=mmap(NULL,span,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    assert(map!=MAP_FAILED);
    io.pool.mem=map;io.pool.size=span;io.offset[G44_META]=at;
    for(unsigned i=0;i<2;i++){
        int fd=open(argv[3+i],O_RDONLY);
        assert(fd>=0);
        uint8_t *addr=(uint8_t *)map+io.offset[i];
        assert(mmap(addr,io.size[i],PROT_READ,MAP_PRIVATE|MAP_FIXED,fd,0)==addr);
        assert(!close(fd));
    }
    assert(!validate_weights(&io,&plan));
    memset(bond,0xa5,sizeof(bond_words));
    io.bond.mem=bond;io.bond.size=sizeof(bond_words);
    const uint32_t ids[4]={248045,198,222,1234};
    const size_t width=4*io.hidden*4;
    assert(!stage(&io,ids,4,0,0));
    uint8_t expected[32768];
    size_t n;
    assert(!read_file(argv[5],expected,sizeof(expected),&n) && n==width);
    assert(!memcmp(bond+16384,expected,width));
    for(size_t i=0;i<16384;i++) assert(bond[i]==0xa5);
    for(size_t i=16384+width;i<sizeof(bond_words);i++) assert(bond[i]==0xa5);
    printf("PASS M4 Bond input %zu B, stride %u B, aperture guards\n",width,io.hidden*4);
    return munmap(map,span)!=0;
}
