/* Weight/metadata pages live in the existing model and work arenas. An
 * ordinary tile alternates halves. Block-16 interleaves Gate and Up with
 * disjoint logical scatter buffers, one per half. */
enum {
    P21B_DOT = 0x4000, P21B_SCALE = 0x18000, P21B_POST = 0x24000,
    P21B_OUT = 0x28000, P21B_WEIGHT = 0x30000,
    P21B_RESULT = 0x80000, P21B_META = 0x200000, P21B_META_BYTES = 0x200000
};

typedef struct {
    unsigned weight[2], scale, post, result;
    unsigned n, k, groups, bytes, cols, planes, block, bias;
} p21b_matrix;

typedef struct {
    const p21b_matrix *mat;
    unsigned first, width, half, scales;
} p21b_tile;

/* Eq and Perm must be contiguous for each tile. Keep the immutable packing
 * next to the model so the two-port TMA can fetch it without a host trip. */
static int p21b_post(c11b_z15 *d, const c21_projection *p, p21b_matrix *m)
{
    if (!m->block)
        return p->bias && resident_offset(d, p->bias, p->n * 4u, &m->post);
    for (unsigned i = 0; i < d->p21a_meta_count; ++i)
        if (d->p21a_meta[i].weights == m->weight[0]) {
            m->post = d->p21a_meta[i].offset;
            return 0;
        }
    const size_t bytes = p->n * 8u;
    if (d->p21a_meta_count >= 2 * QWEN_LAYERS ||
        bytes > P21B_META_BYTES - d->p21a_meta_used)
        return -1;
    uint8_t metadata[QWEN_INTER * 8u];
    for (unsigned first = 0; first < p->n; first += m->cols) {
        const unsigned left = p->n - first;
        const unsigned width = left < m->cols ? left : m->cols;
        memcpy(metadata + first * 8u, p->eq + first * 4u, width * 4u);
        memcpy(metadata + first * 8u + width * 4u, p->perm + first * 4u, width * 4u);
    }
    m->post = (d->p22_b ? d->p22_meta : d->ring + P21B_META) + d->p21a_meta_used;
    if (host_write(d, m->post, metadata, bytes))
        return -1;
    d->p21a_meta[d->p21a_meta_count].weights = m->weight[0];
    d->p21a_meta[d->p21a_meta_count++].offset = m->post;
    d->p21a_meta_used += (unsigned)bytes;
    return 0;
}

static int p21b_shape(c11b_z15 *d, const c21_projection *p, p21b_matrix *m, unsigned index)
{
    *m = (p21b_matrix){.result = d->ring + P21B_RESULT + index * (d->p22_b ? 0x10000u : 0x100000u),
        .n = p->n, .k = p->k, .groups = p->k / 64, .bytes = p->bits * 8,
        .cols = p->k == QWEN_INTER ? 128u : 256u, .planes = p->fine ? 2u : 1u,
        .block = !!p->perm, .bias = !!p->bias};
    if ((p->k != QWEN_HIDDEN && p->k != QWEN_INTER) || !p->n || p->n > QWEN_VOCAB ||
        (p->n & 31u) || (p->bits != 4 && p->bits != 8) ||
        (m->block && (p->n != QWEN_INTER || p->bits != 4 || p->k != QWEN_HIDDEN ||
                      !p->eq || p->bias)) || (!m->block && p->fine) ||
        P21B_WEIGHT + m->planes * m->groups * m->cols * m->bytes > Z15_HALF_BYTES)
        return -1;
    const unsigned bytes = p->n * m->groups * m->bytes;
    const unsigned scale_cols = m->block ? p->n / 16 : p->n;
    if (resident_offset(d, p->weights, bytes, &m->weight[0]) ||
        (p->fine && resident_offset(d, p->fine, bytes, &m->weight[1])) ||
        resident_offset(d, p->scale, m->groups * scale_cols * 4u, &m->scale))
        return -1;
    if (m->block && (repack_w4(d, p->weights, p->n, 64, &m->weight[0]) ||
                     (p->fine && repack_w4(d, p->fine, p->n, 64, &m->weight[1]))))
        return -1;
    return p21b_post(d, p, m);
}

static p21b_tile p21b_at(const p21b_matrix *matrices, unsigned count, unsigned i)
{
    const p21b_matrix *m = matrices + i % count;
    const unsigned first = i / count * m->cols, left = m->n - first;
    const unsigned width = left < m->cols ? left : m->cols;
    return (p21b_tile){m, first, width, (m->block && count == 1 ? 0 : i & 1u) * Z15_HALF_BYTES, m->block ? width / 16 : width};
}

static int p21b_weights(c11b_z15 *d, p21b_tile t, unsigned plane)
{
    const p21b_matrix *m = t.mat;
    const unsigned bytes = t.width * m->bytes;
    if (d->p22_tri_weights) {
        const unsigned src = m->weight[plane] + t.first * m->bytes;
        const unsigned dst = t.half + P21B_WEIGHT + plane * m->groups * bytes;
        const unsigned stride = m->n * m->bytes;
        z15_p22_rect rect[3] = {{0}};
        unsigned next = 0, mask = 0;
        for (unsigned lane = 0; lane < 3; ++lane) {
            const unsigned rows = (m->groups - next + 2u - lane) / (3u - lane);
            if (rows) {
                rect[lane] = (z15_p22_rect){Z15_POOL_BASE + src + next * stride,
                    dst + next * bytes, bytes, rows, stride, bytes, lane + 1u, 0};
                next += rows;
                mask |= 1u << lane;
            }
        }
        return p22_tri_wait(d, mask, rect);
    }
    return transfer_2d(d, m->weight[plane] + t.first * m->bytes,
                       t.half + P21B_WEIGHT + plane * m->groups * bytes,
                       bytes, m->groups, m->n * m->bytes, 0);
}

static int p21b_metadata(c11b_z15 *d, p21b_tile t)
{
    const p21b_matrix *m = t.mat;
    const unsigned n = m->block ? m->n / 16 : m->n;
    const unsigned first = m->block ? t.first / 16 : t.first;
    const unsigned post_bytes = m->block ? 8 : 4;
    return (m->planes == 2 && p21b_weights(d, t, 1)) ||
           transfer_2d(d, m->scale + first * 4u, t.half + P21B_SCALE,
                       t.scales * 4u, m->groups, n * 4u, 0) ||
           ((m->bias || m->block) &&
            transfer_2d(d, m->post + t.first * post_bytes, t.half + P21B_POST,
                        t.width * post_bytes, 1, t.width * post_bytes, 0));
}

static uint32_t p22_read_word(const uint8_t *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 |
           (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static int p21b_epilogue(c11b_z15 *d, p21b_tile t, z15_p22_rank *rank, int defer_rank)
{
    const p21b_matrix *m = t.mat;
    if (rank) {
        const z15_p22_shard shard = {
            t.half + P21B_DOT, t.half + P21B_SCALE, t.half + P21B_OUT,
            t.half + m->k, t.half + P21B_POST, t.width, m->groups, t.width * 4u, t.scales * 4u, m->bias
        };
        if (queue_open(d) ||
            (defer_rank ? z15_p22_top1_begin : z15_p22_top1)(d->queue, d->capabilities, rank, t.first, &shard))
            return -1;
        d->queue_pending = 1;
        memset(d->config_known + Z15_EW_A / 4, 0, (Z15_EW_FLAGS - Z15_EW_A) / 4 + 1);
        return 0;
    }
    const word regs[] = {
        {Z15_EW_A, t.half + P21B_DOT}, {Z15_EW_B, t.half + P21B_SCALE},
        {Z15_EW_C, t.half + P21B_OUT}, {Z15_EW_D, t.half + m->k},
        {Z15_EW_LENGTH, m->block ? m->n : t.width}, {Z15_EW_SHAPE, t.width | m->groups << 16},
        {Z15_EW_FLAGS, 14u | (m->block ? 256u : 0u) | (m->planes == 2 ? 512u : 0u) | (m->bias ? 16384u : 0u)},
        {Z15_GS_DOT_STRIDE, t.width * 4u}, {Z15_GS_WEIGHT_STRIDE, t.scales * 4u},
        {Z15_GS_POST_BASE, t.half + P21B_POST}, {Z15_GS_WINDOW, 0}
    };
    return config(d, regs, sizeof(regs) / sizeof(regs[0])) || action(d, Z15_START_EW);
}

enum {
    P21B_A8_IN_HALF0 = 1u,
    P21B_FIRST_WEIGHT_READY = 2u,
    P21B_PIPELINE_RANK = 4u,
    P21B_KEEP_FIRST_BLOCK = 8u
};

static int p21b_plan(c11b_z15 *d, const p21b_matrix *m, unsigned count, z15_p22_rank *rank,
                     unsigned flags)
{
    const unsigned tiles = (m->n + m->cols - 1) / m->cols * count;
    const unsigned activation_bytes = m->k + 320;
    const unsigned tma_idle = Z15_TMA_BUSY | Z15_TMA_FAULT;
    if ((!(flags & P21B_A8_IN_HALF0) && dma(d, d->ring, 0, activation_bytes, 0)) ||
        (tiles > 1 && dma(d, d->ring, Z15_HALF_BYTES, activation_bytes, 0)) ||
        (!(flags & P21B_FIRST_WEIGHT_READY) && p21b_weights(d, p21b_at(m, count, 0), 0)) ||
        p21b_metadata(d, p21b_at(m, count, 0)))
        return -1;
    for (unsigned i = 0; i < tiles; ++i) {
        const p21b_tile t = p21b_at(m, count, i);
        const p21b_matrix *a = t.mat;
        const int more = i + 1 < tiles;
        const p21b_tile next = more ? p21b_at(m, count, i + 1) : t;
        const unsigned bytes = t.width * a->bytes;
        const int overlap = !d->p22_tri_weights && more && next.half != t.half;
        if (queue_add(d, CMDQ_ZERO, Z15_TMA_STATUS, tma_idle))
            return -1;
        for (unsigned g = 0; g < a->groups; ++g)
            for (unsigned plane = 0; plane < a->planes; ++plane) {
                if (gemm_at(d, t.half + g * 64,
                            t.half + P21B_WEIGHT + (plane * a->groups + g) * bytes,
                            t.half + P21B_DOT + (g * a->planes + plane) * t.width * 4u,
                            1, t.width, 64, a->bytes == 32 ? P17_SIGNED_W4 : 0))
                    return -1;
                if (!g && !plane && i) {
                    const p21b_tile prior = p21b_at(m, count, i - 1);
                    if (!rank && !a->block && dma(d, a->result + prior.first * 4u,
                                        prior.half + P21B_OUT, prior.width * 4u, 1))
                        return -1;
                }
                if (!g && !plane && overlap && p21b_weights(d, next, 0))
                    return -1;
            }
        if (ready(d, Z15_NPU_DONE, Z15_NPU_BUSY) || p21b_epilogue(d, t, rank, overlap && (flags & P21B_PIPELINE_RANK)) ||
            (overlap && p21b_metadata(d, next)) || ready(d, Z15_NPU_DONE, Z15_NPU_BUSY) ||
            (more && !overlap && (p21b_weights(d, next, 0) || p21b_metadata(d, next))))
            return -1;
        if (!more && !a->block &&
            dma(d, a->result + (rank ? 0 : t.first * 4u), t.half + P21B_OUT, rank ? 32u : t.width * 4u, 1))
            return -1;
    }
    if (m->block)
        for (unsigned j = !!(flags & P21B_KEEP_FIRST_BLOCK); j < count; ++j)
            if (dma(d, m[j].result, j * Z15_HALF_BYTES + P21B_OUT, m[j].n * 4u, 1))
                return -1;
    return 0;
}

static int p21b_run(c11b_z15 *d, const c21_projection *p, unsigned count, int32_t *const *out, unsigned *picks)
{
    p21b_matrix m[2];
    static_key key = {.kind = picks ? 22 : 21, .n = count};
    z15_p22_rank rank;
    if (picks && (count != 1 || p->n != QWEN_VOCAB || p->perm || z15_p22_rank_init(&rank, 8, 0)))
        return -1;
    uint8_t activation[QWEN_INTER + 320] = {0};
    for (unsigned i = 0; i < count; ++i) {
        if (p21b_shape(d, p + i, m + i, i))
            return -1;
        key.weights[2 * i] = m[i].weight[0];
        key.weights[2 * i + 1] = m[i].weight[1];
    }
    if (d->p22_b && p->n == QWEN_VOCAB && !picks)
        return -1;
    if (count == 2 && (!m[0].block || !m[1].block || m[0].k != m[1].k || m[0].n != m[1].n ||
                       p[0].a8 != p[1].a8 || p[0].as != p[1].as))
        return -1;
    memcpy(activation, p->a8, p->k);
    for (unsigned g = 0; g < m->groups; ++g) {
        const uint32_t value = (uint32_t)p->as[g];
        if (value > 1048575u)
            return -1;
        memcpy(activation + p->k + 4 * g, &value, sizeof(value));
    }
    if (host_write(d, d->ring, activation, p->k + 320))
        return -1;
    const int hit = cached_start(d, &key);
    if (hit < 0 || (!hit && p21b_plan(d, m, count, picks ? &rank : NULL, 0)))
        return -1;
    if (picks) {
        uint8_t result[32];
        if (host_read_as(d, m[0].result, result, sizeof(result), VALENCE_READ_HEAD))
            return -1;
        picks[0] = p22_read_word(result);
        picks[1] = p22_read_word(result + 8);
        return picks[0] >= QWEN_VOCAB || picks[1] >= QWEN_VOCAB ? -1 : 0;
    }
    for (unsigned i = 0; i < count; ++i) {
        const c21_projection *a = p + i;
        if (host_read_as(d, m[i].result, out[i], a->n * 4u, a->n == QWEN_VOCAB ? VALENCE_READ_HEAD :
                         a->n == QWEN_INTER ? VALENCE_READ_GATE_UP :
                         a->k == QWEN_INTER ? VALENCE_READ_DOWN : a->bias ? VALENCE_READ_QKV : VALENCE_READ_O))
            return -1;
    }
    return 0;
}

static int p21b_project(void *opaque, const c21_projection *p, int32_t *out)
{
    /* A Block-16 matrix normally enters via the paired Gate/Up callback. */
    return p21b_run(opaque, p, 1, &out, NULL);
}

static int p21b_pair(void *opaque, const c21_projection *p, int32_t *gate, int32_t *up)
{
    int32_t *const out[] = {gate, up};
    return p21b_run(opaque, p, 2, out, NULL);
}

static int p21b_head(void *opaque, const c21_projection *p, unsigned picks[2])
{
    return p21b_run(opaque, p, 1, NULL, picks);
}
