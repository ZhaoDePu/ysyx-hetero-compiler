/* Independent source and DDR golden for the 64 KiB roundtrip. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
enum { POOL = 256 * 1024, LENGTH = 64 * 1024, DST = 2 * LENGTH };
int main(int argc, char **argv)
{
    static unsigned char memory[POOL];
    uint32_t x = UINT32_C(0x28c01234);
    size_t i;
    if (argc != 2 || (strcmp(argv[1], "input") && strcmp(argv[1], "expected")))
        return 2;
    for (i = 0; i < LENGTH; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        memory[i] = (unsigned char)x;
        memory[DST+i] = 0xa5;
    }
    if (!strcmp(argv[1], "expected"))
        memcpy(memory+DST, memory, LENGTH);
    return fwrite(memory, 1, sizeof(memory), stdout) == sizeof(memory) ? 0 : 1;
}
