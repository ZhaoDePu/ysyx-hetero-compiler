#define _POSIX_C_SOURCE 200809L
#include "ysyx_rt.h"
#include "z15_regs.h"
#include "z15_cmdq.h"

#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { unsigned probes; } fixture_t;

static int read_word(void *ctx, uint32_t reg, uint32_t *value)
{
    fixture_t *f = ctx;
    *value = 0;
    switch (reg) {
    case Z15_EXT_VERSION:
    case Z15_CAP_FLAGS: {
        ++f->probes;
        const struct timespec cost = {0, 13000000};
        nanosleep(&cost, NULL);
        break;
    }
    case Z15_MAGIC: *value = Z15_MAGIC_VALUE; break;
    case Z15_VERSION: *value = Z15_VERSION_VALUE; break;
    case Z15_STATUS:
        *value = Z15_LOCKED | Z15_NPU_DONE | Z15_GPU_DONE | Z15_DMA_DONE;
        break;
    default: break;
    }
    return 0;
}

static int write_word(void *ctx, uint32_t reg, uint32_t value)
{
    (void)ctx; (void)reg; (void)value;
    return 0;
}

static int put(void *ctx, uint32_t offset, const void *data, size_t bytes)
{
    (void)ctx; (void)offset; (void)data; (void)bytes;
    return 0;
}

static int get_data(void *ctx, uint32_t offset, void *data, size_t bytes)
{
    (void)ctx; (void)offset;
    memset(data, 0, bytes);
    return 0;
}

static int sync(void *ctx, uint32_t offset, size_t bytes, int direction)
{
    (void)ctx; (void)offset; (void)bytes; (void)direction;
    return 0;
}

int main(int argc, char **argv)
{
    assert(argc == 2);
    FILE *fp = fopen(argv[1], "rb");
    assert(fp && !fseek(fp, 0, SEEK_END));
    const long n = ftell(fp);
    assert(n > 0 && !fseek(fp, 0, SEEK_SET));
    uint8_t *bytes = malloc((size_t)n);
    assert(bytes && fread(bytes, 1, (size_t)n, fp) == (size_t)n);
    assert(!fclose(fp));
    ysyx_program_t *program = NULL;
    assert(!ysyx_program_open(bytes, (size_t)n, &program, NULL));
    const size_t symbols = ysyx_program_symbol_count(program);
    ysyx_input_t *inputs = calloc(symbols, sizeof(*inputs));
    assert(inputs);
    size_t used = 0;
    for (size_t i = 0; i < symbols; ++i) {
        ysyx_symbol_t symbol;
        assert(!ysyx_program_symbol(program, i, &symbol));
        if (!(symbol.flags & YSYX_REQUIRED))
            continue;
        char *name = calloc(symbol.name_bytes + 1, 1);
        void *data = calloc(symbol.bytes, 1);
        assert(name && data);
        memcpy(name, symbol.name, symbol.name_bytes);
        inputs[used++] = (ysyx_input_t){name, data, symbol.bytes};
    }
    fixture_t f = {0};
    const ysyx_hal_t hal = {&f, read_word, write_word, put, get_data, sync, NULL, NULL};
    ysyx_kv_session_t *session = NULL;
    assert(!setenv("YSYX_EXEC_MODE", "auto", 1));
    assert(!ysyx_kv_begin(program, &hal, inputs, used, &session, NULL));
    assert(f.probes == 0);
    for (uint32_t i = 0; i < ysyx_kv_step_count(program); ++i) {
        ysyx_stats_t stats = {0};
        assert(!ysyx_kv_step(session, i, &stats, NULL, NULL));
    }
    assert(f.probes == 0);
    ysyx_kv_close(session);
    for (size_t i = 0; i < used; ++i) {
        free((void *)inputs[i].name);
        free((void *)inputs[i].data);
    }
    free(inputs);
    ysyx_program_close(program);
    free(bytes);
    puts("C18C TinyLM auto skips extension probe for attach and all KV segments PASS");
    return 0;
}
