#include "../ysyx_rt.c"

#include <assert.h>

int main(int argc, char **argv)
{
    assert(argc == 2);
    FILE *input = fopen(argv[1], "rb");
    assert(input && !fseek(input, 0, SEEK_END));
    const long length = ftell(input);
    assert(length > 0 && !fseek(input, 0, SEEK_SET));
    uint8_t *image = malloc((size_t)length);
    assert(image && fread(image, 1, (size_t)length, input) == (size_t)length);
    assert(!fclose(input));
    ysyx_program_t *model = NULL;
    const char *error = NULL;
    assert(!ysyx_program_open(image, (size_t)length, &model, &error));
    assert(model->kv_steps > 0);
    assert(!ysyx_program_dualhp_eligible(model));

    unsigned steps = 0;
    uint32_t first = 0;
    for (uint32_t end = 0; end < model->sections[COMMANDS].count; ++end) {
        if (get(record(model, COMMANDS, end), 0) != KV_YIELD)
            continue;
        assert(kv_segment_sparse(model, first, end));
        z15_cmdq_plan *plan = NULL;
        ysyx_stats_t stats = {0};
        assert(!record_range(model, &plan, &stats, first, end, &error));
        assert(z15_cmdq_count(plan) < z15_cmdq_batches(plan) * 128u);
        z15_cmdq_destroy(plan);
        first = end + 1;
        ++steps;
    }
    assert(steps == model->kv_steps);
    ysyx_program_close(model);
    free(image);
    printf("C18B KV zero-record routing precheck PASS (%u sparse segments)\n", steps);
    return 0;
}
