"""Emit an instrumented copy of the frozen C99 reference for offline fixtures."""
import pathlib
import sys

source = pathlib.Path(sys.argv[1]).read_text()
entry = "static const int32_t *process_q16(qwen_reference *m, unsigned token, int logits)"
assert source.count(entry) == 1
prefix = r"""
#include <stdio.h>
#include <errno.h>
static const char *c22_directory;
static unsigned c22_target;
static FILE *c22_trace_file(unsigned layer, unsigned pos, const char *kind)
{
    if (pos != c22_target || (layer != 0 && layer != 12 && layer != 23))
        return NULL;
    char path[4096];
    int n = snprintf(path, sizeof(path), "%s/l%02u-s%03u-%s.dat",
                     c22_directory, layer, pos + 1, kind);
    FILE *f = n > 0 && (size_t)n < sizeof(path) ? fopen(path, "wb") : NULL;
    if (!f) { perror("c22 fixture"); exit(1); }
    return f;
}
static void c22_write(FILE *f, const void *data, size_t bytes)
{
    if (fwrite(data, 1, bytes, f) != bytes) { perror("write fixture"); exit(1); }
}
static void c22_close(FILE *f)
{
    if (fclose(f)) { perror("close fixture"); exit(1); }
}
"""
source = source.replace(entry, prefix + "\n" + entry)
start = source.index(entry)
tail = source[start:]
edits = (
    (
        "        if (q16_norm_input(m, i, b->rms_in, &input, capture_norm))",
        """        FILE *trace = c22_trace_file(i, m->position, "rms");
        if (trace) {
            c22_write(trace, m->x, sizeof(m->x));
            c22_write(trace, b->rms_in, sizeof(m->x));
        }
""",
    ),
    (
        "        const matrix *const qkv[]",
        """        if (trace) {
            c22_write(trace, m->norm, sizeof(m->norm));
            c22_write(trace, input.a8, QWEN_HIDDEN);
            c22_write(trace, input.groups, QWEN_HIDDEN / 16);
            c22_close(trace);
        }
""",
    ),
    (
        "        if (m->c12_device.rope",
        """        trace = c22_trace_file(i, m->position, "attn");
        if (trace) {
            c22_write(trace, m->q, sizeof(m->q));
            c22_write(trace, m->k, sizeof(m->k));
            c22_write(trace, m->v, sizeof(m->v));
        }
""",
    ),
    (
        "        c18c_add(&m->profile.attention_ns, begin);",
        """        if (trace) {
            const size_t slot = 272;
            c22_write(trace, m->packed_kv + (size_t)i * m->context * slot,
                      (m->position + 1) * slot);
            c22_write(trace, m->mix, sizeof(m->mix));
            c22_write(trace, input.a8, QWEN_HIDDEN);
            c22_write(trace, input.groups, QWEN_HIDDEN / 16);
            c22_close(trace);
        }
""",
    ),
    (
        "        swiglu(m->gate, m->up, m->exp);",
        """        trace = c22_trace_file(i, m->position, "swi");
        if (trace) {
            c22_write(trace, m->gate, sizeof(m->gate));
            c22_write(trace, m->up, sizeof(m->up));
        }
""",
    ),
    (
        "        c18c_add(&m->profile.swiglu_ns, begin);",
        """        if (trace) {
            c22_write(trace, m->gate, sizeof(m->gate));
            c22_write(trace, input.a8, QWEN_INTER);
            c22_write(trace, input.groups, QWEN_INTER / 16);
            c22_close(trace);
        }
""",
    ),
)
for needle, additions in edits:
    if needle not in tail:
        raise RuntimeError(f"reference capture point missing: {needle}")
    tail = tail.replace(needle, additions + needle, 1)
source = source[:start] + tail
source += r"""
int main(int argc, char **argv)
{
    if (argc < 5)
        return 2;
    c22_directory = argv[2];
    const unsigned length = (unsigned)atoi(argv[3]);
    if (length < 1 || length > 512)
        return 2;
    c22_target = length - 1;
    qwen_reference *model = qwen_reference_open(argv[1]);
    if (c21_qwen_enable(model, 1) || !model->grouped_a8 || model->kv_bits != 8)
        return 1;
    for (unsigned i = 0; i < length; ++i) {
        unsigned id = (unsigned)atoi(argv[4 + i % (unsigned)(argc - 4)]);
        if (!process_q16(model, id, i == c22_target))
            return 1;
    }
    char path[4096];
    int n = snprintf(path, sizeof(path), "%s/s%03u-logits.dat", c22_directory, length);
    FILE *f = (n > 0 && (size_t)n < sizeof(path)) ? fopen(path, "wb") : NULL;
    if (!f)
        return 1;
    c22_write(f, model->logits, sizeof(model->logits));
    c22_close(f);
    qwen_reference_close(model);
    return 0;
}
"""
pathlib.Path(sys.argv[2]).write_text(source)
