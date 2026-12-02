"""Build C25 + independently selectable experimental PV without changing production C."""
import argparse
from pathlib import Path
import subprocess

from tools.c24.build_references import replace


def transform(source):
    start, end = source.index("int p22_gqa_width("), source.index("int p22_gqa(")
    impl = source[start:end]
    impl = replace(impl, "const uint8_t *exp_le, int32_t *out)",
                   "const uint8_t *exp_le, int32_t *out, unsigned mode)")
    impl = impl.replace("P22_CONTEXT", "C25B_CONTEXT")
    impl = replace(impl, "int64_t mix[128]", "__int128_t mix[128]")
    impl = replace(impl, "out[d] = clamp(rounded(mix[d], total));",
                   "{ const __int128_t x=mix[d], mag=x<0 ? -x : x;\n"
                   "              const int64_t y=(int64_t)((mag+total/2)/total);\n"
                   "              out[d]=clamp(x<0 ? -y : y); }")
    impl = replace(impl, "        uint64_t total = 0;",
                   "        uint64_t total = 0;\n        uint32_t coefficients[C25B_CONTEXT];")
    impl = replace(impl, "                total += coeff;",
                   "                total += coeff;\n                if (mode) {\n"
                   "                    coefficients[j] = coeff;\n                    continue;\n                }")
    impl = replace(impl, "\n        for (unsigned d = 0; d < dim; ++d)\n",
                   "\n        if (mode) {\n            pv_block(cache, valid, group, dim, coefficients, total, mode, out);\n"
                   "            continue;\n        }\n        for (unsigned d = 0; d < dim; ++d)\n")
    # The experimental wide projection range includes INT32_MIN.
    # This replacement preserves all historical packed inputs and avoids UB.
    source = replace(source, "    int32_t peak = 0;",
                     "    uint32_t peak = 0;")
    source = replace(source, "const int32_t mag = x[i] < 0 ? -x[i] : x[i];",
                     "const uint32_t mag = x[i] < 0 ? (uint32_t)(-(int64_t)x[i]) : (uint32_t)x[i];")
    return (source + '\n#include <string.h>\nenum { C25B_CONTEXT = 32768 };\n'
            '#include "pv.inc"\n' + impl.replace("p22_gqa_width(", "c25b_gqa_width("))


def build(base, out):
    out.mkdir(parents=True, exist_ok=True)
    src = (base / "model.c").read_text()
    src = replace(src, "fmt, probe_layers;", "fmt, probe_layers, pv_mode, wide_qv;")
    src = replace(src, "    const size_t elements = (size_t)rows * cols;",
                  "    const size_t elements = (size_t)rows * cols;\n"
                  "    const unsigned fmt = m->fmt == 3 ? (rows == P22_VOCAB ? 1u : 2u) : m->fmt;")
    first, end = src.index("static int matrix("), src.index("static int parse(")
    matrix = src[first:end].replace("m->fmt==1", "fmt==1").replace("m->fmt!=1", "fmt!=1")
    src = src[:first] + matrix.replace("cols, bits, m->fmt, m->group", "cols, bits, fmt, m->group") + src[end:]
    src = replace(src, "(m->fmt==2 && m->group==32)", "((m->fmt==2 || m->fmt==3) && m->group==32)")

    src = replace(src, "int q15_step(", """int c25b_configure(model *m, unsigned mode, unsigned layers, unsigned wide_qv)
{
    if (!m || m->position || mode > 3 || layers > LAYERS || wide_qv > 1)
        return -1;
    m->pv_mode = mode;
    m->probe_layers = layers;
    m->wide_qv = wide_qv;
    return 0;
}
int c25b_gqa_width(const int32_t *, const uint8_t *, unsigned, unsigned, unsigned,
                   const uint8_t *, int32_t *, unsigned);
int q15_step(""")
    src = replace(src, "p22_gqa_width(m->q, cache, pos + 1, HEADS, DIM, m->exp, m->mix)",
                  "(m->pv_mode ? c25b_gqa_width(m->q, cache, pos + 1, HEADS, DIM, m->exp, m->mix, m->pv_mode)"
                  " : p22_gqa_width(m->q, cache, pos + 1, HEADS, DIM, m->exp, m->mix))")
    for name in ("q", "k", "v", "gate", "up"):
        src = replace(src, f"project(&b->{name}, &a, m->{name}, 0);",
                      f"project(&b->{name}, &a, m->{name}, m->wide_qv);")
    (out / "model.c").write_text(src)
    (out / "vc.c").write_text(transform(Path("runtime/p22_contract/p22_vc.c").read_text()))
    keys = ("LAYERS", "HIDDEN", "INTER", "HEADS", "DIM")
    for tag, values in ((5, (24, 896, 4864, 14, 64)), (15, (28, 1536, 8960, 12, 128))):
        subprocess.run(["gcc", "-O3", "-mavx2", "-std=c99", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
                        "-shared", "-fPIC", "-Iruntime", "-Iruntime/p22_contract", "-Itools/c25", "-Itools/c25b",
                        *[f"-DCFG_{k}={v}" for k, v in zip(keys, values)], str(out / "model.c"), str(out / "vc.c"),
                        "-lm", "-o", str(out / f"q{tag}.so")], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    build(a.baseline, a.out)
