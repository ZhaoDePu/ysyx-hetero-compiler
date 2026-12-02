"""Build private experimental C copies. Historical runtime sources are never edited."""
import argparse
from pathlib import Path
import subprocess

def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"unexpected source anchor: {old}")
    return source.replace(old, new)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    model = Path("runtime/c23_qwen15b.c").read_text()
    model = replace(model, "    LAYERS = 28", "    C24_MAX_CONTEXT = 8192, LAYERS = 28")
    model = replace(model, "    unsigned position;", "    unsigned position, p_block;\n    const uint8_t *long_rope;")
    model = replace(model, "P22_CONTEXT * STRIDE)))", "C24_MAX_CONTEXT * STRIDE)))")
    model = replace(model, "int q15_step(", """int q15_experiment(model *m, unsigned p_block, const uint8_t *long_rope)
{
    if (!m || p_block > C24_MAX_CONTEXT)
        return -1;
    m->p_block = p_block;
    m->long_rope = long_rope;
    return 0;
}

int q15_rewind(model *m, unsigned position)
{
    if (!m || position > m->position)
        return -1;
    m->position = position;
    return 0;
}

int c24_gqa_width(const int32_t *, const uint8_t *, unsigned, unsigned, unsigned,
                 const uint8_t *, int32_t *, unsigned);

int q15_step(""")
    model = replace(model, "m->position >= P22_CONTEXT", "m->position >= (m->long_rope ? C24_MAX_CONTEXT : P22_CONTEXT)")
    model = replace(model, "m->rope + (size_t)pos", "(m->long_rope ? m->long_rope : m->rope) + (size_t)pos")
    model = replace(model, "i * P22_CONTEXT * STRIDE", "i * C24_MAX_CONTEXT * STRIDE")
    model = replace(model, "p22_gqa_width(m->q, cache, pos + 1, HEADS, DIM, m->exp, m->mix)",
                    "c24_gqa_width(m->q, cache, pos + 1, HEADS, DIM, m->exp, m->mix, m->p_block)")
    vc = Path("runtime/p22_contract/p22_vc.c").read_text()
    start, end = vc.index("int p22_gqa_width("), vc.index("int p22_gqa(")
    impl = vc[start:end]
    impl = impl.replace("const uint8_t *exp_le, int32_t *out)", "const uint8_t *exp_le, int32_t *out, unsigned block)")
    impl = impl.replace("P22_CONTEXT", "C24_MAX_CONTEXT")
    impl = replace(impl, "        uint64_t total = 0;", "        uint32_t coefficients[C24_MAX_CONTEXT];\n        uint64_t total = 0;")
    impl = replace(impl, "                total += coeff;", "                total += coeff;\n                if (block) {\n                    coefficients[j] = coeff;\n                    continue;\n                }")
    impl = replace(impl, "\n        for (unsigned d = 0; d < dim; ++d)\n", "\n        if (block) {\n            pv_int8(cache, valid, group, dim, coefficients, total, block, out);\n            continue;\n        }\n        for (unsigned d = 0; d < dim; ++d)\n")
    # Maintain the same exact dot product while using 32-bit vector products for the usual range.
    impl = replace(impl, "        int64_t max = INT64_MIN;", """        int64_t max = INT64_MIN;
        int narrow = 1;
        for (unsigned d = 0; d < dim; ++d)
            narrow &= q[d] >= -16384 && q[d] <= 16384;""")
    impl = replace(impl, "                for (unsigned d = 0; d < dim; ++d)\n                    dot += (int64_t)q[d] * signed_byte(k[d]);", """                if (narrow) {
                    int32_t dot32 = 0;
                    for (unsigned d = 0; d < dim; ++d)
                        dot32 += q[d] * signed_byte(k[d]);
                    dot = dot32;
                } else {
                    for (unsigned d = 0; d < dim; ++d)
                        dot += (int64_t)q[d] * signed_byte(k[d]);
                }""")
    vc += "\nenum { C24_MAX_CONTEXT = 8192 };\n" + Path("tools/c24/pv.inc").read_text() + impl.replace("p22_gqa_width(", "c24_gqa_width(")
    (out / "q15.c").write_text(model)
    (out / "vc.c").write_text(vc)
    flags = ["-std=c99", "-O3", "-mavx2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared"]
    subprocess.run(["gcc", *flags, "-Iruntime", "-Iruntime/p22_contract", str(out / "q15.c"),
                    str(out / "vc.c"), "-o", str(out / "q15.so")], check=True)
    draft = Path("runtime/c11_qwen_ref.c").read_text()
    draft += """
int c24_draft_rewind(qwen_reference *m, unsigned position)
{
    if (!m || position > m->position)
        return -1;
    m->position = position;
    return 0;
}
"""
    (out / "draft.c").write_text(draft)
    subprocess.run(["gcc", *flags, "-Iruntime", str(out / "draft.c"), "-lm",
                    "-o", str(out / "draft.so")], check=True)

if __name__ == "__main__":
    main()
