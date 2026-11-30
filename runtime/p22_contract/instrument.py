"""Build a scratch-only replay that routes each nonlinear through P22."""
import argparse
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("runtime", type=Path)
p.add_argument("scratch", type=Path)
a = p.parse_args()
a.scratch.mkdir(parents=True, exist_ok=True)

def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"address for materializing P22 replay drifted: {old}")
    return text.replace(old, new, 1)

src = (a.runtime / "c11_qwen_ref.c").read_text()
epi = (a.runtime / "c21_qwen_p21a.inc").read_text()
src = replace_once(src, '#include "c21_qwen_p21a.inc"', '#include "p22_replay_epilogue.inc"')

counter = r"""
#include "p22_vc.h"
#include <inttypes.h>
#include <stdio.h>
static uint64_t p22_calls[7];
static void p22_routed(void)
{
    fprintf(stderr, "P22_ROUTES rms=%" PRIu64 " quant=%" PRIu64 " swiglu=%" PRIu64
            " rope=%" PRIu64 " pack=%" PRIu64 " gqa=%" PRIu64 " top=%" PRIu64 "\n",
            p22_calls[0], p22_calls[1], p22_calls[2], p22_calls[3], p22_calls[4],
            p22_calls[5], p22_calls[6]);
}
"""
# Place counters after the preprocessor feature setup and before all call sites.
src = replace_once(src, "static uint32_t u32(const uint8_t *p)",
                   counter + "\nstatic uint32_t u32(const uint8_t *p)")
src = replace_once(src, "    const int32_t peak = (int32_t)c17_peak(src, width);",
                   """    if (width == P22_GROUP) {
        ++p22_calls[1];
        return p22_quant(src, out, width);
    }
    const int32_t peak = (int32_t)c17_peak(src, width);""")
src = replace_once(src, "    const uint64_t sum = (uint64_t)c17_dot(x, x, QWEN_HIDDEN);",
                   """    if (!p22_calls[0]++)
        (void)atexit(p22_routed);
    p22_rms(x, gamma, out);
    return;
    const uint64_t sum = (uint64_t)c17_dot(x, x, QWEN_HIDDEN);""")
src = replace_once(src, """static void rotate(int32_t *x, unsigned heads, const uint8_t *table)
{""", """static void rotate(int32_t *x, unsigned heads, const uint8_t *table)
{
    ++p22_calls[3];
    p22_rotate(x, heads, table);
    return;
""")
src = replace_once(src, """static void swiglu(int32_t *gate, const int32_t *up, const uint8_t *exp)
{""", """static void swiglu(int32_t *gate, const int32_t *up, const uint8_t *exp)
{
    ++p22_calls[2];
    p22_swiglu(gate, up, QWEN_INTER, exp);
    return;
""")
src = replace_once(src, """        c12_cache_pack_outliers(record, head);
    else""", """        c12_cache_pack_outliers(record, head);
    else if (m->kv_bits == 8) {
        ++p22_calls[4];
        p22_pack_kv8(head, record);
    } else""")
src = replace_once(src, "static int g11b_attention(qwen_reference *m, unsigned layer, const int32_t *keys,",
                   """static int p22_gqa_layer(const qwen_reference *m, unsigned layer, int32_t *out)
{
    ++p22_calls[5];
    return p22_gqa(m->q, m->packed_kv + (size_t)layer * m->context * P22_CACHE_TOKEN,
                   m->position + 1, m->exp, out);
}

static int g11b_attention(qwen_reference *m, unsigned layer, const int32_t *keys,""")
src = replace_once(src, """    const unsigned count = m->position + 1, stride = (count + 15) & ~15u;""",
                   """    if (m->kv_bits == 8 && m->p21a_enabled)
        return p22_gqa_layer(m, layer, m->mix);
    const unsigned count = m->position + 1, stride = (count + 15) & ~15u;""")
src = replace_once(src, """            causal_attention(m, m->keys, m->values);""",
                   """            if (m->kv_bits == 8 && m->p21a_enabled) {
                if (p22_gqa_layer(m, i, m->mix))
                    return -1;
            } else {
                causal_attention(m, m->keys, m->values);
            }""")
epi = replace_once(epi, "    p21a_top1 head = {{0, 0}, {UINT32_MAX, UINT32_MAX}};",
                   "    p22_top head;\n    p22_top_init(&head);")
epi = replace_once(epi, """                if (is_head)
                    p21a_top1_add(&head, tile[i], oc);""", "")
epi = replace_once(epi, """            if (!is_head || m->p21a_export_logits) {""", """
            if (is_head && p22_top_push(&head, first, tile, width))
                abort();
            if (!is_head || m->p21a_export_logits) {""")
before = epi.index("        const uint32_t rank[8]")
after = epi.index("        m->g11b_picks_valid", before)
epi = epi[:before] + """        ++p22_calls[6];
        uint8_t mailbox[32] = {0};  /* Retain the existing simulated bus ledger. */
        uint32_t normal, masked;
        if (p22_top_finish(&head, 0, &normal, mailbox) ||
            p22_top_finish(&head, 1, &masked, NULL))
            abort();
        m->g11b_picks[0] = normal;
        m->g11b_picks[1] = masked;
""" + epi[after:]
(a.scratch / "p22_replay_ref.c").write_text(src)
(a.scratch / "p22_replay_epilogue.inc").write_text(epi)
