/* Current P22B hardware serializes a TRI group against all compute owners. */
enum {
    P22_KV_LAYER_BYTES = Z15_P22_CONTEXT * Z15_P22_KV_RECORD,
    P22_KV_BYTES = QWEN_LAYERS * P22_KV_LAYER_BYTES,
    P22_WORK = 1 << 20, P22_TRANSIENT = 768 << 10
};

static int p22_b_pool(c11b_z15 *d)
{
    const uint64_t kv = ((uint64_t)d->resident_bytes + 4095u) & ~UINT64_C(4095);
    const uint64_t work = kv + P22_KV_BYTES + P21B_META_BYTES;
    const uint64_t queue = work + P22_WORK;
    if (queue + P22_TRANSIENT > Z15_POOL_SIZE - CMDQ_POOL_TAIL_GUARD ||
        d->queue_pending || d->cache_count || d->p21a_meta_used)
        return -1;
    d->p22_b = 1;
    d->p22_kv = (uint32_t)kv;
    d->p22_meta = d->p22_kv + P22_KV_BYTES;
    d->ring = (uint32_t)work;
    d->queue_base = (uint32_t)queue;
    d->cache_floor = Z15_POOL_SIZE - CMDQ_POOL_TAIL_GUARD;
    d->transient_reserve = P22_TRANSIENT;
    return 0;
}

static int p22_hp3(c11b_z15 *d, unsigned ddr, unsigned sram, unsigned bytes,
                   int store, unsigned tag)
{
    const z15_p22_rect rect[3] = {
        {0}, {0}, {Z15_POOL_BASE + ddr, sram, bytes, 1, bytes, bytes, tag, store}
    };
    return p22_tri_wait(d, 4, rect);
}

static int p22_gqa_tiles(c11b_z15 *d, unsigned layer_ddr, unsigned valid,
                         unsigned query, unsigned context, unsigned stage)
{
    unsigned tag = 3;
    const unsigned prefix_bytes = (valid * Z15_P22_KV_RECORD + 31u) & ~31u;
    const int keep_prefix = prefix_bytes <= Z15_HALF_BYTES - stage;
    if (keep_prefix && p22_hp3(d, layer_ddr, stage, prefix_bytes, 0, tag++))
        return -1;
    for (unsigned head = 0; head < QWEN_HEADS; ++head) {
        z15_p22_attention state = {0};
        if (z15_p22_gqa_begin(d->queue, d->capabilities, &state, query + head * 256, valid, head))
            return -1;
        for (unsigned pass = 0; pass < 2; ++pass)
            for (unsigned first = 0; first < valid; first += Z15_P22_KV_TILE) {
                const unsigned left = valid - first;
                const unsigned n = left < Z15_P22_KV_TILE ? left : Z15_P22_KV_TILE;
                const unsigned bytes = (n * Z15_P22_KV_RECORD + 31u) & ~31u;
                const unsigned local = stage + (keep_prefix ? first * Z15_P22_KV_RECORD : 0u);
                if ((!keep_prefix && p22_hp3(d, layer_ddr + first * Z15_P22_KV_RECORD, local, bytes, 0, tag++)) ||
                    z15_p22_gqa_tile(d->queue, d->capabilities, &state, local,
                                     context + head * 256, first, n, pass))
                    return -1;
            }
    }
    return 0;
}

static int p22_attention(void *opaque, unsigned layer, unsigned pos,
                         const int32_t *q, const int32_t *k, const int32_t *v,
                         const uint8_t *rope, int8_t *a8, int32_t *scale, uint8_t *captured_kv)
{
    c11b_z15 *d = opaque;
    if (!d->p22_b || layer >= QWEN_LAYERS || pos >= Z15_P22_CONTEXT)
        return -1;
    enum { INPUT = 0xc8000, COEFF = 0xc9200, Q = 0xca000, PAIR = 0xcb000,
           CTX = 0xcc000, A8 = 0xcd000, SCALE = 0xcd400, STAGE = 0xd0000 };
    const unsigned staging = d->ring + 0x10000, output = d->ring + 0x20000;
    const unsigned odd = pos & 1u, layer_ddr = d->p22_kv + layer * P22_KV_LAYER_BYTES;
    const unsigned pair_bytes = 2 * Z15_P22_KV_RECORD;
    const unsigned pair = layer_ddr + (pos - odd) * Z15_P22_KV_RECORD;
    const unsigned active_record = PAIR + odd * Z15_P22_KV_RECORD;
    const unsigned valid = pos + 1;
    uint8_t scale_wire[64];
    int32_t qkv[QWEN_HIDDEN + 2 * QWEN_KV_HEADS * QWEN_HEAD_DIM];
    memcpy(qkv, q, QWEN_HIDDEN * sizeof(*q));
    memcpy(qkv + QWEN_HIDDEN, k, QWEN_KV_HEADS * QWEN_HEAD_DIM * sizeof(*k));
    memcpy(qkv + QWEN_HIDDEN + QWEN_KV_HEADS * QWEN_HEAD_DIM, v,
           QWEN_KV_HEADS * QWEN_HEAD_DIM * sizeof(*v));
    const uint8_t empty_pair[2 * Z15_P22_KV_RECORD] = {0};
    if (host_write(d, staging, qkv, sizeof(qkv)) ||
        host_write(d, staging + sizeof(qkv), rope, 256) ||
        (!odd && host_write(d, staging + sizeof(qkv) + 256, empty_pair, pair_bytes)) ||
        dma(d, staging, INPUT, sizeof(qkv), 0) ||
        dma(d, staging + sizeof(qkv), COEFF, 256, 0) ||
        (odd ? p22_hp3(d, pair, PAIR, pair_bytes, 0, 1) :
               dma(d, staging + sizeof(qkv) + 256, PAIR, pair_bytes, 0)) ||
        queue_open(d) || z15_p22_rope_kv(d->queue, d->capabilities, INPUT, COEFF, Q, active_record))
        return -1;
    d->queue_pending = 1;
    if (p22_hp3(d, pair, PAIR, pair_bytes, 1, 2))
        return -1;
    if (p22_gqa_tiles(d, layer_ddr, valid, Q, CTX, STAGE))
        return -1;
    if (z15_p22_g64(d->queue, d->capabilities, QWEN_HIDDEN, CTX, A8, SCALE))
        return -1;
    memset(d->config_known + Z15_EW_A / 4, 0, (Z15_EW_FLAGS - Z15_EW_A) / 4 + 1);
    if (dma(d, output, A8, QWEN_HIDDEN, 1) ||
        dma(d, output + QWEN_HIDDEN, SCALE, sizeof(scale_wire), 1) ||
        host_read(d, output, a8, QWEN_HIDDEN) ||
        host_read(d, output + QWEN_HIDDEN, scale_wire, sizeof(scale_wire)))
        return -1;
    for (unsigned i = 0; i < QWEN_HIDDEN / 64; ++i)
        scale[i] = (int32_t)p22_read_word(scale_wire + 4 * i);
    if (captured_kv && host_read(d, pair + odd * Z15_P22_KV_RECORD, captured_kv, Z15_P22_KV_RECORD))
        return -1;
    return 0;
}
