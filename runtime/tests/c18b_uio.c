#include "../hal_linux_uio.c"

#include <assert.h>
#include <stdio.h>

int main(void)
{
    static const size_t lengths[] = {0, 1, 3, 4, 7, 8, 15, 16, 17, 63, 64, 65, 4099};
    uint8_t memory[4256] __attribute__((aligned(64)));
    uint8_t source[4192] __attribute__((aligned(64)));
    uint8_t output[4192] __attribute__((aligned(64)));

    for (size_t i = 0; i < sizeof(source); ++i)
        source[i] = (uint8_t)(i ^ (i >> 8) ^ 0x35);
    for (int scalar = 0; scalar < 2; ++scalar) {
        assert(!setenv("YSYX_UIO_SCALAR_IO", scalar ? "1" : "0", 1));
        linux_hal_t hal = {.ddr = memory, .scalar_ddr = ddr_scalar_requested()};
        for (size_t i = 0; i < sizeof(lengths) / sizeof(*lengths); ++i)
            for (unsigned offset = 0; offset < 32; ++offset)
                for (unsigned buffer = 0; buffer < 16; ++buffer) {
                    const size_t bytes = lengths[i];
                    memset(memory, 0xc1, sizeof(memory));
                    memset(output, 0xe7, sizeof(output));
                    assert(!ddr_write(&hal, 64 + offset, source + buffer, bytes));
                    assert(!ddr_read(&hal, 64 + offset, output + buffer, bytes));
                    assert(!memcmp(source + buffer, output + buffer, bytes));
                    assert(memory[63 + offset] == 0xc1);
                    assert(memory[64 + offset + bytes] == 0xc1);
                    assert(output[buffer + bytes] == 0xe7);
                }
        assert(ddr_read(&hal, Z15_POOL_SIZE - 1, output, 2));
        assert(ddr_write(&hal, Z15_POOL_SIZE, source, 1));
        assert(!ddr_read(&hal, Z15_POOL_SIZE, output, 0));
        assert(!ddr_write(&hal, Z15_POOL_SIZE, source, 0));
    }
    puts("C18B UIO scalar and wide DDR transfers PASS");
    return 0;
}
