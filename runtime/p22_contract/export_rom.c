/* Export immutable ROM bytes through the same validated model loader as C21B. */
#include "../c11_qwen_ref.c"
#include <stdio.h>

static int save(const char *path, const uint8_t *bytes, size_t length)
{
    FILE *f = fopen(path, "wb");
    if (!f)
        return -1;
    const int ok = fwrite(bytes, 1, length, f) == length;
    return fclose(f) || !ok ? -1 : 0;
}

int main(int argc, char **argv)
{
    if (argc != 4)
        return 2;
    qwen_reference *m = qwen_reference_open(argv[1]);
    if (!c21_qwen_compatible(m) || m->context != 2048) {
        qwen_reference_close(m);
        return 1;
    }
    const int failed = save(argv[2], m->exp, EXP_POINTS * 4u) ||
                       save(argv[3], m->rope, (size_t)m->context * 256u);
    qwen_reference_close(m);
    return failed;
}
