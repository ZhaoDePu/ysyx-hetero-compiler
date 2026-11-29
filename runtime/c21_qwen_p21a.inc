/* Host-executed model of a TC producer and an SRAM-resident P21A consumer.
 * Only the resulting transfer records leave the modeled PL boundary. */
#include "p21a_epilogue.h"

int c21_qwen_compatible(const qwen_reference *m)
{
    return m && m->block16 == 4 && m->kv_bits == 8 && m->grouped_a8 && m->group == P21A_GROUP;
}

int c21_qwen_enable(qwen_reference *m, int export_logits)
{
    if (!m || m->position || m->c12_hardware_layers || m->block16 != 4 ||
        m->kv_bits != 8 || !m->grouped_a8 || m->group != P21A_GROUP)
        return -1;
    m->p21a_enabled = 1;
    m->p21a_export_logits = !!export_logits;
    return 0;
}

c21_qwen_io c21_qwen_transfers(const qwen_reference *m)
{
    return m ? m->p21a_io : (c21_qwen_io){0};
}

#ifdef P21A_VECTOR_TRACE
static void p21a_trace_projection(const qwen_reference *, const matrix *, const activation *, unsigned);
#endif

static void p21a_projection(qwen_reference *m, const matrix *mat, const activation *input,
                            int32_t *output, unsigned layer)
{
    const unsigned groups = mat->inputs / P21A_GROUP;
    const unsigned row_bytes = P21A_GROUP * mat->bits / 8;
    const unsigned passes = mat->fine ? 2u : 1u;
    const unsigned is_head = layer == QWEN_LAYERS;
    int32_t scatter[QWEN_INTER];
    p21a_top1 head = {{0, 0}, {UINT32_MAX, UINT32_MAX}};
    int sums[P21A_MAX_GROUPS] = {0};
    if (mat->bits == 4)
        for (unsigned g = 0; g < groups; ++g)
            for (unsigned i = 0; i < P21A_GROUP; ++i)
                sums[g] += input->a8[g * P21A_GROUP + i];

    for (unsigned first = 0; first < mat->outputs; first += P21A_TILE) {
        const unsigned left = mat->outputs - first;
        const unsigned width = left < P21A_TILE ? left : P21A_TILE;
        int32_t tile[P21A_TILE];
        if (mat->permutation) {
            const unsigned panels = mat->outputs / 16;
            for (unsigned offset = 0; offset < width; offset += 16) {
                const unsigned panel = (first + offset) / 16;
                unsigned e;
                uint64_t gains[P21A_MAX_GROUPS], max_gain = 1;
                int32_t acc[16] = {0};
                for (unsigned g = 0; g < groups; ++g) {
                    gains[g] = (uint64_t)u32(mat->scale + (g * panels + panel) * 4u) *
                               (uint32_t)input->groups[g];
                    if (gains[g] > max_gain)
                        max_gain = gains[g];
                }
                e = p21a_exponent(max_gain);
                for (unsigned g = 0; g < groups; ++g)
                    for (unsigned pass = 0; pass < passes; ++pass) {
                        const uint8_t *weights = pass ? mat->fine : mat->packed;
                        weights += (panel * groups + g) * 16u * row_bytes;
                        const unsigned c = p21a_coefficient(gains[g], e, pass);
                        for (unsigned lane = 0; lane < 16; ++lane) {
                            const int32_t dot = group_dot(weights + lane * row_bytes,
                                input->a8 + g * P21A_GROUP, P21A_GROUP, 4, sums[g]);
                            acc[lane] += p21a_block16_term(dot, c);
                        }
                    }
                for (unsigned lane = 0; lane < 16; ++lane) {
                    const unsigned oc = panel * 16 + lane;
                    tile[offset + lane] = p21a_block16_q16(acc[lane],
                        u32(mat->equalizer + oc * 4u), e);
                    scatter[u32(mat->permutation + oc * 4u)] = tile[offset + lane];
                }
            }
        } else {
            int64_t acc[P21A_TILE] = {0};
            for (unsigned g = 0; g < groups; ++g) {
                const size_t at = (size_t)g * mat->outputs + first;
                const uint8_t *weights = mat->packed + at * row_bytes;
                const uint8_t *scales = mat->scale + at * 4u;
                for (unsigned i = 0; i < width; ++i) {
                    const int32_t dot = group_dot(weights + i * row_bytes,
                        input->a8 + g * P21A_GROUP, P21A_GROUP, mat->bits, sums[g]);
                    acc[i] += p21a_group_term(dot, u32(scales + i * 4u), (uint32_t)input->groups[g]);
                }
            }
            for (unsigned i = 0; i < width; ++i) {
                const unsigned oc = first + i;
                tile[i] = p21a_clamp(acc[i] + (mat->bias ? s32(mat->bias + oc * 4u) : 0));
                if (is_head)
                    p21a_top1_add(&head, tile[i], oc);
            }
            if (!is_head || m->p21a_export_logits) {
                const size_t bytes = width * sizeof(*output);
                memcpy(output + first, tile, bytes);
                if (is_head)
                    m->p21a_io.diagnostic_bytes += bytes;
                else
                    m->p21a_io.host_bytes += bytes;
            }
        }
    }
#ifdef P21A_VECTOR_TRACE
    p21a_trace_projection(m, mat, input, layer);
#endif
    m->p21a_io.partial_bytes += (uint64_t)groups * mat->outputs * passes * 4u;
    if (mat->permutation) {
        const size_t bytes = mat->outputs * sizeof(*output);
        memcpy(output, scatter, bytes);
        m->p21a_io.host_bytes += bytes;
    }
    if (is_head) {
        const uint32_t rank[8] = {
            head.id[0], (uint32_t)head.value[0], head.id[1], (uint32_t)head.value[1]
        };
        uint8_t mailbox[sizeof(rank)];
        for (unsigned word = 0; word < sizeof(rank) / sizeof(*rank); ++word)
            for (unsigned byte = 0; byte < 4; ++byte)
                mailbox[word * 4u + byte] = (uint8_t)(rank[word] >> (byte * 8u));
        m->g11b_picks[0] = u32(mailbox);
        m->g11b_picks[1] = u32(mailbox + 8);
        m->g11b_picks_valid = 1;
        m->p21a_io.host_bytes += sizeof(mailbox);
    }
}
