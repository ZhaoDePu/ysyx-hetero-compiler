"""Build an offline Qwen reference with opt-in C22 numerical substitutions."""
from pathlib import Path
import sys

mode = sys.argv[3]
if mode not in ("swi", "all"):
    raise ValueError("mode should be swi or all")
s = Path(sys.argv[1]).read_text()
anchor = "static const int32_t *process_q16(qwen_reference *m, unsigned token, int logits)"
part = s.index(anchor)
header, tail = s[:part], s[part:]
tail = tail.replace("swiglu(m->gate, m->up, m->exp);",
                    """if (getenv("C22_EMULATE"))
            c22_swiglu(m->gate, m->up);
        else
            swiglu(m->gate, m->up, m->exp);""", 1)
if mode == "all":
    for a, b in (("rotate(m->q, QWEN_HEADS, rope);", "if (getenv(\"C22_EMULATE\")) c22_rotate(m->q, QWEN_HEADS, m->position); else rotate(m->q, QWEN_HEADS, rope);"),
                 ("rotate(m->k, QWEN_KV_HEADS, rope);", "if (getenv(\"C22_EMULATE\")) c22_rotate(m->k, QWEN_KV_HEADS, m->position); else rotate(m->k, QWEN_KV_HEADS, rope);"),
                 ("g11b_attention(m, i, keys, values)", "(getenv(\"C22_EMULATE\") ? c22_attention(m, keys, values) : g11b_attention(m, i, keys, values))")):
        if a not in tail:
            raise ValueError(f"C11 reference substitution point missing: {a}")
        tail = tail.replace(a, b, 1)
Path(sys.argv[2]).write_text(header + '#include "emulate.inc"\n' + tail)
