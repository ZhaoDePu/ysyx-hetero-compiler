#include "z15_p22.h"
#include "z15_regs.h"

typedef struct { unsigned reg, value; } reg_word;
typedef struct { uint32_t at, bytes; } sram_span;

static int same_half(const sram_span *s, unsigned n)
{
    const unsigned half = s[0].at / Z15_HALF_BYTES;
    const unsigned high = (half + 1u) * Z15_HALF_BYTES;
    if (half >= 2)
        return 0;
    for (unsigned i = 0; i < n; ++i)
        if (!s[i].bytes || (s[i].at & 3u) || s[i].at / Z15_HALF_BYTES != half ||
            s[i].bytes > high - s[i].at)
            return 0;
    return 1;
}

static int overlap(sram_span a, sram_span b)
{
    return a.at < b.at + b.bytes && b.at < a.at + a.bytes;
}

static int emit(z15_cmdq_plan *plan, const reg_word *words, unsigned n, int wait)
{
    if (z15_cmdq_add(plan, CMDQ_ZERO, Z15_STATUS, Z15_NPU_BUSY))
        return -1;
    for (unsigned i = 0; i < n; ++i)
        if (z15_cmdq_add(plan, CMDQ_WRITE, words[i].reg, words[i].value))
            return -1;
    return z15_cmdq_add(plan, CMDQ_WRITE, Z15_CTRL, Z15_START_EW) ||
           (wait && z15_cmdq_add(plan, CMDQ_ONE, Z15_STATUS, Z15_NPU_DONE)) ? -1 : 0;
}

int z15_p22_rank_init(z15_p22_rank *rank, unsigned words, unsigned mask_stop)
{
    if (!rank || (words != 1 && words != 4 && words != 8) || mask_stop > 1 || (words != 1 && mask_stop))
        return -1;
    *rank = (z15_p22_rank){0, words, mask_stop};
    return 0;
}

static int top1(z15_cmdq_plan *plan, unsigned caps, z15_p22_rank *rank,
                 unsigned first, const z15_p22_shard *t, int wait)
{
    const unsigned need = Z15_CAP_CMDQ | Z15_CAP_P21A_EPILOGUE | Z15_CAP_P22_TOP1;
    if ((caps & need) != need || !plan || !rank || !t || first != rank->next ||
        first >= Z15_P22_VOCAB || !t->channels || t->channels > Z15_P22_TOP_TILE ||
        t->channels > Z15_P22_VOCAB - first || !t->groups || t->groups > 128 ||
        t->has_bias > 1 || (t->result & 31u) ||
        (rank->words != 1 && rank->words != 4 && rank->words != 8) || rank->mask_stop > 1 ||
        (rank->words != 1 && rank->mask_stop) || (t->dot_stride & 3u) || (t->weight_stride & 3u))
        return -1;
    const unsigned width = t->channels * 4u;
    const uint64_t dots = (uint64_t)(t->groups - 1) * t->dot_stride + width;
    const uint64_t scales = (uint64_t)(t->groups - 1) * t->weight_stride + width;
    if (dots > Z15_HALF_BYTES || scales > Z15_HALF_BYTES ||
        t->dot_stride < width || t->weight_stride < width)
        return -1;
    const sram_span span[] = {
        {t->result, 32}, {t->dot, (unsigned)dots}, {t->weight_scale, (unsigned)scales},
        {t->act_scale, t->groups * 4u}, {t->bias, width}
    };
    const unsigned count = 4 + t->has_bias;
    if (!same_half(span, count))
        return -1;
    for (unsigned i = 1; i < count; ++i)
        if (overlap(span[0], span[i]))
            return -1;
    const unsigned final = first + t->channels == Z15_P22_VOCAB;
    const unsigned flags = 14u | t->has_bias << 14 | 1u << 15 |
                           (!first ? 1u << 16 : 0u) | final << 17 | rank->mask_stop << 18;
    const reg_word config[] = {
        {Z15_EW_A, t->dot}, {Z15_EW_B, t->weight_scale}, {Z15_EW_C, t->result},
        {Z15_EW_D, t->act_scale}, {Z15_EW_LENGTH, rank->words}, {Z15_EW_SHAPE, t->channels | t->groups << 16},
        {Z15_EW_CHANNELS, (first & 1023u) | ((first >> 10) << 16)}, {Z15_EW_FLAGS, flags},
        {Z15_GS_DOT_STRIDE, t->dot_stride}, {Z15_GS_WEIGHT_STRIDE, t->weight_stride},
        {Z15_GS_POST_BASE, t->has_bias ? t->bias : 0}, {Z15_GS_WINDOW, 0}
    };
    z15_cmdq_allow_p21a(plan);
    if (emit(plan, config, sizeof(config) / sizeof(*config), wait))
        return -1;
    rank->next += t->channels;
    return 0;
}


int z15_p22_top1(z15_cmdq_plan *plan, unsigned caps, z15_p22_rank *rank,
                 unsigned first, const z15_p22_shard *t)
{
    return top1(plan, caps, rank, first, t, 1);
}

int z15_p22_top1_begin(z15_cmdq_plan *plan, unsigned caps, z15_p22_rank *rank,
                 unsigned first, const z15_p22_shard *t)
{
    return top1(plan, caps, rank, first, t, 0);
}
static int q8(z15_cmdq_plan *plan, unsigned caps, z15_p22_q8_op op, unsigned n,
               uint32_t x, uint32_t y, uint32_t a8, uint32_t scale, int wait)
{
    const unsigned need = Z15_CAP_CMDQ | Z15_CAP_P22_Q8;
    if (!plan || (caps & need) != need ||
        (op == Z15_P22_RMS ? n != 896 : op != Z15_P22_SWIGLU || !n || n > 4864 || (n & 63u)) ||
        ((a8 | scale) & 31u))
        return -1;
    const sram_span span[] = {{x, n * 4u}, {y, n * 4u}, {a8, n},
                              {scale, (n / 16u + 31u) & ~31u}};
    if (!same_half(span, sizeof(span) / sizeof(*span)) || overlap(span[2], span[3]))
        return -1;
    for (unsigned i = 0; i < 2; ++i)
        if (overlap(span[i], span[2]) || overlap(span[i], span[3]))
            return -1;
    const reg_word config[] = {
        {Z15_EW_A, x}, {Z15_EW_B, y}, {Z15_EW_C, a8}, {Z15_EW_D, scale}, {Z15_EW_LENGTH, n},
        {Z15_EW_FLAGS, op == Z15_P22_RMS ? 0x000fu : 0x010fu}
    };
    return emit(plan, config, sizeof(config) / sizeof(*config), wait);
}


int z15_p22_q8(z15_cmdq_plan *plan, unsigned caps, z15_p22_q8_op op, unsigned n,
               uint32_t x, uint32_t y, uint32_t a8, uint32_t scale)
{
    return q8(plan, caps, op, n, x, y, a8, scale, 1);
}

int z15_p22_q8_begin(z15_cmdq_plan *plan, unsigned caps, z15_p22_q8_op op, unsigned n,
               uint32_t x, uint32_t y, uint32_t a8, uint32_t scale)
{
    return q8(plan, caps, op, n, x, y, a8, scale, 0);
}
int z15_p22_route_weights(const z15_p22_extensions *ops, const z15_p22_tma_job *s,
                          const uint16_t weight[3])
{
    static const unsigned port[] = {0, 1, 3};
    if (!ops || !ops->tma || !s || !weight || !s->bytes ||
        ((s->ddr | s->sram | s->bytes) & 31u) || s->store ||
        s->ddr < Z15_POOL_BASE || (uint64_t)s->ddr + s->bytes > (uint64_t)Z15_POOL_BASE + Z15_POOL_SIZE - CMDQ_POOL_TAIL_GUARD ||
        s->sram >= Z15_SCRATCH_SIZE || s->bytes > Z15_HALF_BYTES - s->sram % Z15_HALF_BYTES)
        return -1;
    const uint32_t total_weight = (uint32_t)weight[0] + weight[1] + weight[2];
    const uint32_t stripes = (s->ddr % 4096u + s->bytes + 4095u) / 4096u;
    if (!total_weight || stripes - 1u > UINT32_MAX - s->tag)
        return -1;
    uint32_t sent[3] = {0};
    for (uint32_t offset = 0, ordinal = 0; offset < s->bytes; ++ordinal) {
        const uint32_t left = s->bytes - offset, ddr = s->ddr + offset;
        const uint32_t page = 4096u - ddr % 4096u;
        const uint32_t count = left < page ? left : page;
        int64_t best = INT64_MIN;
        unsigned route = 0;
        for (unsigned i = 0; i < 3; ++i) {
            if (!weight[i])
                continue;
            const int64_t credit = (int64_t)(offset + count) * weight[i] -
                                   (int64_t)sent[i] * total_weight;
            if (credit > best) {
                best = credit;
                route = i;
            }
        }
        const z15_p22_tma_job job = {ddr, s->sram + offset, count, s->tag + ordinal, port[route], 0};
        if (ops->tma(ops->ctx, &job))
            return -1;
        sent[route] += count;
        offset += count;
    }
    return 0;
}

static int ext_ew(z15_cmdq_plan *p, unsigned a, unsigned b, unsigned c, unsigned d,
                  unsigned n, unsigned channels, unsigned flags, int wait)
{
    const reg_word w[] = {
        {Z15_EW_A, a}, {Z15_EW_B, b}, {Z15_EW_C, c}, {Z15_EW_D, d}, {Z15_EW_LENGTH, n},
        {Z15_EW_CHANNELS, channels}, {Z15_EW_FLAGS, flags}
    };
    return emit(p, w, sizeof(w) / sizeof(*w), wait);
}

int z15_p22_rope_kv(z15_cmdq_plan *p, unsigned caps, unsigned a, unsigned b,
                    unsigned q, unsigned record)
{
    const unsigned need = Z15_CAP_CMDQ | Z15_CAP_P22_GQA;
    const sram_span s[] = {{a, 4608}, {b, 256}, {q, 3584}, {record, Z15_P22_KV_RECORD}};
    if (!p || (caps & need) != need || !same_half(s, 4))
        return -1;
    for (unsigned i = 2; i < 4; ++i)
        for (unsigned j = 0; j < i; ++j)
            if (overlap(s[i], s[j]))
                return -1;
    return ext_ew(p, a, b, q, record, 0, 0, 0x020f, 1);
}

static int g64(z15_cmdq_plan *p, unsigned caps, unsigned n, unsigned x,
                unsigned a8, unsigned scale, int wait)
{
    const unsigned need = Z15_CAP_CMDQ | Z15_CAP_P22_GQA | Z15_CAP_P22_Q8;
    if (!p || (caps & need) != need || !n || n > 4864 || (n & 63u) || ((a8 | scale) & 31u))
        return -1;
    const sram_span s[] = {{x, n * 4u}, {a8, n}, {scale, (n / 16u + 31u) & ~31u}};
    if (!same_half(s, 3) || overlap(s[0], s[1]) || overlap(s[0], s[2]) || overlap(s[1], s[2]))
        return -1;
    return ext_ew(p, x, 0, a8, scale, n, 0, 0x060f, wait);
}


int z15_p22_g64(z15_cmdq_plan *p, unsigned caps, unsigned n, unsigned x,
                unsigned a8, unsigned scale)
{
    return g64(p, caps, n, x, a8, scale, 1);
}

int z15_p22_g64_begin(z15_cmdq_plan *p, unsigned caps, unsigned n, unsigned x,
                unsigned a8, unsigned scale)
{
    return g64(p, caps, n, x, a8, scale, 0);
}
int z15_p22_gqa_begin(z15_cmdq_plan *p, unsigned caps, z15_p22_attention *s, unsigned q,
                      unsigned valid, unsigned head)
{
    const unsigned need = Z15_CAP_CMDQ | Z15_CAP_P22_GQA;
    const sram_span span[] = {{q, 256}};
    if (!p || !s || s->valid || (caps & need) != need || !valid || valid > Z15_P22_CONTEXT ||
        head >= 14 || !same_half(span, 1) || ext_ew(p, q, 0, 0, 0, valid, head, 0x030f, 1))
        return -1;
    *s = (z15_p22_attention){valid, 0, 0};
    return 0;
}

int z15_p22_gqa_tile(z15_cmdq_plan *p, unsigned caps, z15_p22_attention *s,
                     unsigned kv, unsigned result, unsigned first, unsigned n, unsigned values)
{
    const unsigned need = Z15_CAP_CMDQ | Z15_CAP_P22_GQA;
    if (!p || !s || (caps & need) != need || !s->valid || values != s->values ||
        first != s->first || first >= s->valid)
        return -1;
    const unsigned remaining = s->valid - first;
    const sram_span span[] = {{kv, n * Z15_P22_KV_RECORD}, {result, 256}};
    if (n != (remaining < Z15_P22_KV_TILE ? remaining : Z15_P22_KV_TILE) ||
        !same_half(span, 2) || overlap(span[0], span[1]) ||
        ext_ew(p, kv, first, result, 0, n, 0, values ? 0x0c0f : 0x040f, 1))
        return -1;
    s->first += n;
    if (s->first == s->valid) {
        if (values)
            s->valid = 0;
        else
            s->values = 1;
        s->first = 0;
    }
    return 0;
}

int z15_p22_tri(z15_cmdq_plan *p, unsigned caps, unsigned mask, const z15_p22_rect r[3])
{
    uint64_t extent[3] = {0}, ddr_end[3] = {0};
    unsigned stores = 0;
    if (!p || !r || !(caps & Z15_CAP_P22_TRI) || !mask || (mask & ~7u))
        return -1;
    for (unsigned lane = 0; lane < 3; ++lane) {
        if (!(mask & (1u << lane)))
            continue;
        const z15_p22_rect *a = r + lane;
        if (!a->bytes || !a->rows || a->rows > 65535 || (a->store != 0 && a->store != 1) ||
            ((a->ddr | a->sram | a->bytes | a->ddr_stride | a->sram_stride) & 31u) ||
            a->ddr_stride < a->bytes || a->sram_stride < a->bytes ||
            a->ddr < Z15_POOL_BASE || a->sram >= Z15_SCRATCH_SIZE)
            return -1;
        ddr_end[lane] = (uint64_t)a->ddr + (uint64_t)(a->rows - 1) * a->ddr_stride + a->bytes;
        extent[lane] = (uint64_t)(a->rows - 1) * a->sram_stride + a->bytes;
        if (ddr_end[lane] > (uint64_t)Z15_POOL_BASE + Z15_POOL_SIZE - CMDQ_POOL_TAIL_GUARD ||
            extent[lane] > Z15_HALF_BYTES - a->sram % Z15_HALF_BYTES)
            return -1;
        /* Each batch owns disjoint SRAM rectangles. */
        for (unsigned i = 0; i < lane; ++i)
            if (extent[i] && ((a->sram < r[i].sram + extent[i] && r[i].sram < a->sram + extent[lane]) ||
                              ((a->store || r[i].store) && a->ddr < ddr_end[i] && r[i].ddr < ddr_end[lane])))
                return -1;
        stores |= (unsigned)a->store << lane;
    }
    if (z15_cmdq_allow_p22_tri(p, caps) || z15_cmdq_add(p, CMDQ_IDLE, 0, 0))
        return -1;
    for (unsigned lane = 0; lane < 3; ++lane) {
        if (!(mask & (1u << lane)))
            continue;
        const z15_p22_rect *a = r + lane;
        const uint32_t v[] = {a->ddr, a->sram, a->bytes, a->rows, a->ddr_stride, a->sram_stride, a->tag};
        for (unsigned j = 0; j < sizeof(v) / sizeof(*v); ++j)
            if (z15_cmdq_add(p, CMDQ_WRITE, 0x300u + lane * 0x40u + j * 4u, v[j]))
                return -1;
    }
    if (z15_cmdq_add(p, CMDQ_WRITE, 0x3c0u, mask | stores << 4) ||
        z15_cmdq_add(p, CMDQ_ZERO, 0x3c0u, mask) ||
        z15_cmdq_add(p, CMDQ_ZERO, 0x3c0u, mask << 16) ||
        z15_cmdq_add(p, CMDQ_ONE, 0x3c0u, mask << 8))
        return -1;
    return 0;
}
