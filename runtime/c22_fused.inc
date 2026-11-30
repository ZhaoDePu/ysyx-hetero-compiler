/* Token graph for the frozen P22B ABI. Cross-half tile results use a
 * PL-owned DDR work page. The hidden vector stays in Half-0 until the head.
 * No work-page transfer grants ownership to the host. */
enum {
    C22_EMBED = 0x02000, C22_QKV = 0x03000, C22_PROJ = 0x05000,
    C22_GATE_DDR = 0x08000, C22_UP_DDR = 0x0d000, C22_RESULT = 0x12000,
    C22_CAPTURE = 0x12800, C22_QUEUE = 0x20000,
    C22_GPU_PAGE = 0xc0000, C22_HIDDEN_SRAM = C22_GPU_PAGE + 0x8000,
    C22_DELTA = C22_GPU_PAGE + 0xa000, C22_GAMMA = 0xa4000,
    C22_GATE_SRAM = 0xb0000, C22_UP_SRAM = 0xb5000,
    C22_TRIG = 0xcd000, C22_QUERY = 0xbb000, C22_PAIR = 0xbc000,
    C22_CONTEXT = 0xbd000, C22_QKV_SRAM = 0xc0000, C22_KV_STAGE = 0xd0000,
    C22_LONG_KV = 0x08000,
    C22_HIDDEN_BYTES = QWEN_HIDDEN * 4u, C22_RESIDUAL_PC = 0x1000
};

typedef char c22_long_kv_does_not_overlap_live_attention[
    C22_LONG_KV + P22_KV_LAYER_BYTES <= C22_QUERY ? 1 : -1];

typedef struct {
    p21b_matrix proj[C22_PROJECTIONS];
    unsigned input_gamma, ffn_gamma;
} c22_layer_plan;

struct c22_fused {
    c22_layer_plan layers[QWEN_LAYERS];
    p21b_matrix head;
    unsigned final_gamma, rope;
    z15_cmdq_plan *resident;
};

static void c22_close(struct c22_fused *f)
{
    if (f) {
        z15_cmdq_destroy(f->resident);
        free(f);
    }
}

/* Down W8 uses the largest weight tile. Hidden and RoPE live over all
 * projections. The other tensor buffers borrow Half-0 at disjoint times. */
static int c22_shape(c11b_z15 *d, const c21_projection *p, p21b_matrix *m)
{
    return p21b_shape(d, p, m, 0) ||
           P21B_WEIGHT + m->planes * m->groups * m->cols * m->bytes > C22_HIDDEN_SRAM;
}

static int c22_prepare(c11b_z15 *d, const c22_graph *graph)
{
    if (!graph || d->fused || d->queue_pending)
        return -1;
    struct c22_fused *f = calloc(1, sizeof(*f));
    if (!f)
        return -1;
    d->fused = f;
    d->queue_base = d->ring + C22_QUEUE;
    if (resident_offset(d, graph->rope_base, 256, &f->rope) ||
        resident_offset(d, graph->norm_final, C22_HIDDEN_BYTES, &f->final_gamma) ||
        c22_shape(d, &graph->head, &f->head))
        return -1;
    f->head.result = d->ring + C22_RESULT;
    const unsigned output[C22_PROJECTIONS] = {
        C22_QKV, C22_QKV + C22_HIDDEN_BYTES, C22_QKV + C22_HIDDEN_BYTES + 512,
        C22_PROJ, C22_GATE_DDR, C22_UP_DDR, C22_PROJ
    };
    for (unsigned l = 0; l < QWEN_LAYERS; ++l) {
        c22_layer_plan *plan = f->layers + l;
        const c22_layer *layer = graph->layer + l;
        if (resident_offset(d, layer->norm_in, C22_HIDDEN_BYTES, &plan->input_gamma) ||
            resident_offset(d, layer->norm_ffn, C22_HIDDEN_BYTES, &plan->ffn_gamma))
            return -1;
        for (unsigned j = 0; j < C22_PROJECTIONS; ++j) {
            if (c22_shape(d, layer->projections + j, plan->proj + j))
                return -1;
            plan->proj[j].result = d->ring + output[j];
        }
        const p21b_matrix *gate = plan->proj + C22_GATE;
        const p21b_matrix *up = plan->proj + C22_UP;
        if (gate->block != up->block || gate->k != up->k || gate->n != up->n ||
            gate->cols != up->cols)
            return -1;
    }
    for (size_t i = 0; i < sizeof(c22_residual_words) / sizeof(c22_residual_words[0]); ++i)
        if (wr(d, Z15_PROGRAM + C22_RESIDUAL_PC + (unsigned)i * 4, c22_residual_words[i]))
            return -1;
    return 0;
}

static int c22_norm(c11b_z15 *d, unsigned gamma)
{
    return dma(d, gamma, C22_GAMMA, C22_HIDDEN_BYTES, 0) ||
           z15_p22_q8(d->queue, d->capabilities, Z15_P22_RMS, QWEN_HIDDEN,
                      C22_HIDDEN_SRAM, C22_GAMMA, 0, QWEN_HIDDEN) ||
           dma(d, d->ring, 0, QWEN_HIDDEN + 320, 1);
}

static int c22_residual(c11b_z15 *d)
{
    return dma(d, d->ring + C22_PROJ, C22_DELTA, C22_HIDDEN_BYTES, 0) ||
           launch_resident_gpu(d, C22_RESIDUAL_PC, c22_residual_pc, C22_GPU_PAGE) ||
           ready(d, Z15_GPU_DONE, Z15_GPU_BUSY);
}

static int c22_attention(c11b_z15 *d, unsigned layer, unsigned pos)
{
    const unsigned layer_ddr = d->p22_kv + layer * P22_KV_LAYER_BYTES;
    const unsigned odd = pos & 1u;
    const unsigned pair_bytes = 2 * Z15_P22_KV_RECORD;
    const unsigned pair = layer_ddr + (pos - odd) * Z15_P22_KV_RECORD;
    /* All projection tiles have completed, so attention can borrow their
       work region. A full KV prefix ends before the live hidden state. */
    const unsigned stage = (pos + 1u) * Z15_P22_KV_RECORD <= Z15_HALF_BYTES - C22_KV_STAGE ?
                           C22_KV_STAGE : C22_LONG_KV;
    return dma(d, d->ring + C22_QKV, C22_QKV_SRAM, 4608, 0) ||
           p22_hp3(d, pair, C22_PAIR, pair_bytes, 0, 1) ||
           z15_p22_rope_kv(d->queue, d->capabilities, C22_QKV_SRAM, C22_TRIG, C22_QUERY,
                           C22_PAIR + odd * Z15_P22_KV_RECORD) ||
           p22_hp3(d, pair, C22_PAIR, pair_bytes, 1, 2) ||
           p22_gqa_tiles(d, layer_ddr, pos + 1, C22_QUERY, C22_CONTEXT, stage) ||
           z15_p22_g64(d->queue, d->capabilities, QWEN_HIDDEN, C22_CONTEXT, 0, QWEN_HIDDEN) ||
           dma(d, d->ring, 0, QWEN_HIDDEN + 320, 1);
}

static int c22_layer_emit(c11b_z15 *d, const c22_layer_plan *p, unsigned layer, unsigned pos)
{
    const p21b_matrix *m = p->proj;
    if (c22_norm(d, p->input_gamma))
        return -1;
    for (unsigned j = C22_Q; j <= C22_V; ++j)
        if (p21b_plan(d, m + j, 1, NULL, 1))
            return -1;
    if (c22_attention(d, layer, pos) ||
        p21b_plan(d, m + C22_O, 1, NULL, 1) ||
        c22_residual(d) || c22_norm(d, p->ffn_gamma))
        return -1;
    if (m[C22_GATE].block) {
        if (p21b_plan(d, m + C22_GATE, 2, NULL, 1))
            return -1;
    } else {
        if (p21b_plan(d, m + C22_GATE, 1, NULL, 1) ||
            p21b_plan(d, m + C22_UP, 1, NULL, 1))
            return -1;
    }
    return dma(d, m[C22_GATE].result, C22_GATE_SRAM, QWEN_INTER * 4u, 0) ||
           dma(d, m[C22_UP].result, C22_UP_SRAM, QWEN_INTER * 4u, 0) ||
           z15_p22_q8(d->queue, d->capabilities, Z15_P22_SWIGLU, QWEN_INTER,
                      C22_GATE_SRAM, C22_UP_SRAM, 0, QWEN_INTER) ||
           dma(d, d->ring, 0, QWEN_INTER + 320, 1) ||
           p21b_plan(d, m + C22_DOWN, 1, NULL, 1) || c22_residual(d);
}

static int c22_fused_step(void *opaque, const c22_graph *init, unsigned pos, const int32_t *embedding,
                          unsigned *picks, unsigned layer, c12_qwen_capture *capture)
{
    c11b_z15 *d = opaque;
    if (pos >= Z15_P22_CONTEXT || (capture && layer >= QWEN_LAYERS) ||
        d->failed || d->queue_pending || (!d->fused && c22_prepare(d, init)))
        return -1;
    struct c22_fused *f = d->fused;
    if (host_write(d, d->ring + C22_EMBED, embedding, C22_HIDDEN_BYTES))
        return -1;
    memset(d->config_known, 0, sizeof(d->config_known));
    if (dma(d, f->rope + pos * 256, C22_TRIG, 256, 0) ||
        dma(d, d->ring + C22_EMBED, C22_HIDDEN_SRAM, C22_HIDDEN_BYTES, 0))
        return -1;
    const int trace = d->hal->observe && getenv("YSYX_C22_TEST_TRACE");
    for (unsigned l = 0; l < QWEN_LAYERS; ++l)
        if ((trace && wr(d, Z15_SCRATCH, 0xc22b0000u | l)) || c22_layer_emit(d, f->layers + l, l, pos) ||
            (capture && l == layer && dma(d, d->ring + C22_CAPTURE, C22_HIDDEN_SRAM, C22_HIDDEN_BYTES, 1)))
            return -1;
    if (trace && wr(d, Z15_SCRATCH, 0xc22b0000u | QWEN_LAYERS))
        return -1;
    if (picks) {
        z15_p22_rank rank;
        if (z15_p22_rank_init(&rank, 8, 0) || c22_norm(d, f->final_gamma) ||
            p21b_plan(d, &f->head, 1, &rank, 1))
            return -1;
    }
    if (trace && wr(d, Z15_SCRATCH, 0xc22b0000u | (QWEN_LAYERS + 1u)))
        return -1;
    z15_cmdq_plan *plan = d->queue;
    d->queue = NULL;
    d->queue_pending = 0;
    if (z15_cmdq_place_bounded(plan, d->queue_base, d->cache_floor) ||
        z15_cmdq_patch_linked(plan, f->resident, d->hal, &d->queued.upload_bytes) ||
        run_queue(d, plan)) {
        z15_cmdq_destroy(plan);
        d->failed = 1;
        return -1;
    }
    z15_cmdq_destroy(f->resident);
    f->resident = plan;
    if (capture) {
        const unsigned cache = d->p22_kv + layer * P22_KV_LAYER_BYTES + pos * Z15_P22_KV_RECORD;
        capture->cache_bytes = Z15_P22_KV_RECORD;
        if (host_read(d, d->ring + C22_CAPTURE, capture->hidden, C22_HIDDEN_BYTES) ||
            host_read(d, cache, capture->cache, Z15_P22_KV_RECORD))
            return -1;
    }
    if (picks) {
        uint8_t result[32];
        if (host_read_as(d, f->head.result, result, sizeof(result), VALENCE_READ_HEAD))
            return -1;
        picks[0] = p22_read_word(result);
        picks[1] = p22_read_word(result + 8);
        if (picks[0] >= QWEN_VOCAB || picks[1] >= QWEN_VOCAB)
            return -1;
    }
    return 0;
}
