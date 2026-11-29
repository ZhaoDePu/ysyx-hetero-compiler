static int p21a_gather(c11b_z15 *d, unsigned ddr, unsigned sram, unsigned bytes,
                       unsigned rows, unsigned stride)
{
    if (d->cmdq && !getenv("YSYX_P21A_SERIAL"))
        return transfer_2d(d, ddr, sram, bytes, rows, stride, 0) ||
               queue_add(d, CMDQ_ZERO, Z15_TMA_STATUS, Z15_TMA_BUSY | Z15_TMA_FAULT);
    for (unsigned i = 0; i < rows; ++i)
        if (dma(d, ddr + i * stride, sram + i * bytes, bytes, 0))
            return -1;
    return 0;
}

/* Phase 21A VC operation 14, using the hardware's group-major dot rows. */
static int p21a_project_serial(void *opaque, const c21_projection *p, int32_t *out)
{
    c11b_z15 *d = opaque;
    enum { A = 0, W = 0x2000, DOT = 0x10000, SCALE = 0x24000,
           AS = 0x38000, POST = 0x39000, OUT = 0x40000, WBUF = 0x50000, COLS = 256, STRIPE = 32 };
    const unsigned groups = p->k / 64, block = p->perm != NULL;
    const unsigned planes = p->fine ? 2 : 1, row_bytes = p->bits * 8;
    const unsigned stage = d->ring, result = stage + 0x80000;
    unsigned wb[2], sb;
    const size_t weight_bytes = (size_t)p->n * groups * row_bytes;
    const unsigned total_scale = block ? p->n / 16 : p->n;
    uint32_t scales[80] = {0};
    if (!groups || groups > 76 || p->k % 64 || !p->n || p->n > QWEN_VOCAB ||
        (p->n & 15) || (p->bits != 4 && p->bits != 8) ||
        (block && (p->n > QWEN_INTER || p->bits != 4 || groups != 14 || p->bias)) ||
        resident_offset(d, p->weights, weight_bytes, wb) ||
        (p->fine && resident_offset(d, p->fine, weight_bytes, wb + 1)) ||
        resident_offset(d, p->scale, (size_t)groups * total_scale * 4, &sb))
        return -1;
    for (unsigned g = 0; g < groups; ++g) {
        if (p->as[g] < 0 || p->as[g] > 1048575)
            return -1;
        scales[g] = (uint32_t)p->as[g];
    }
    if (host_write(d, stage, p->a8, p->k) ||
        host_write(d, stage + 0x2000, scales, sizeof(scales)))
        return -1;
    const int pipeline = d->cmdq && !block && !getenv("YSYX_P21A_SERIAL") && getenv("YSYX_P21A_PIPELINE");
    /* Block-16 scatter stays in a single output half for the whole tensor. */
    for (unsigned first = 0; first < p->n; first += COLS) {
        const unsigned width = p->n - first < COLS ? p->n - first : COLS;
        const unsigned half = block ? 0 : (first / COLS & 1u) * Z15_HALF_BYTES;
        const unsigned sw = block ? width / 16 : width;
        const unsigned post = stage + 0x4000;
        if (block) {
            uint8_t words[COLS * 8];
            memcpy(words, p->eq + first * 4u, width * 4u);
            memcpy(words + width * 4u, p->perm + first * 4u, width * 4u);
            if (upload(d, half + POST, post, words, width * 8u))
                return -1;
        } else if (p->bias && upload(d, half + POST, post, p->bias + first * 4u, width * 4u)) {
            return -1;
        }
        if (dma(d, stage, half + A, p->k, 0) ||
            dma(d, stage + 0x2000, half + AS, sizeof(scales), 0))
            return -1;
        if (p21a_gather(d, sb + (block ? first / 16 : first) * 4u,
                        half + SCALE, sw * 4u, groups, total_scale * 4u))
            return -1;
        for (unsigned g = 0; g < groups; ++g) {
            for (unsigned plane = 0; plane < planes; ++plane) {
                const unsigned offset = block ? (first * groups + g * 16) : (g * p->n + first);
                const unsigned bytes = (block ? 16 : width) * row_bytes;
                if (pipeline) {
                    if (g % STRIPE == 0 && (g || !first)) {
                        const unsigned rows = groups - g < STRIPE ? groups - g : STRIPE;
                        if (p21a_gather(d, wb[0] + offset * row_bytes, half + WBUF,
                                        bytes, rows, p->n * row_bytes))
                            return -1;
                    }
                } else if (p21a_gather(d, wb[plane] + offset * row_bytes, half + W,
                                       bytes, block ? sw : 1, block ? groups * bytes : bytes)) {
                    return -1;
                }
                const unsigned weights = pipeline ? WBUF + (g % STRIPE) * bytes : W;
                if (gemm_at(d, half + A + g * 64, half + weights,
                            half + DOT + (g * planes + plane) * width * 4u,
                            1, width, 64, p->bits == 4 ? P17_SIGNED_W4 : 0) ||
                    ready(d, Z15_NPU_DONE, Z15_NPU_BUSY))
                    return -1;
            }
        }
        const word regs[] = {
            {Z15_EW_A, half + DOT}, {Z15_EW_B, half + SCALE}, {Z15_EW_C, half + OUT},
            {Z15_EW_D, half + AS}, {Z15_EW_LENGTH, block ? p->n : width},
            {Z15_EW_SHAPE, width | groups << 16},
            {Z15_EW_FLAGS, 14u | (block ? 256u : 0u) | (p->fine ? 512u : 0u) | (p->bias ? 16384u : 0u)},
            {Z15_GS_DOT_STRIDE, width * 4u}, {Z15_GS_WEIGHT_STRIDE, sw * 4u}, {Z15_GS_POST_BASE, half + POST}, {Z15_GS_WINDOW, 0}
        };
        if (config(d, regs, sizeof(regs) / sizeof(regs[0])) || action(d, Z15_START_EW))
            return -1;
        if (pipeline && first + width < p->n) {
            const unsigned left = p->n - first - width;
            const unsigned next = (left < COLS ? left : COLS) * row_bytes;
            if (transfer_2d(d, wb[0] + (first + width) * row_bytes,
                            (half ^ Z15_HALF_BYTES) + WBUF, next,
                            groups < STRIPE ? groups : STRIPE, p->n * row_bytes, 0))
                return -1;
        }
        if (ready(d, Z15_NPU_DONE, Z15_NPU_BUSY) ||
            (pipeline && queue_add(d, CMDQ_ZERO, Z15_TMA_STATUS, Z15_TMA_BUSY | Z15_TMA_FAULT)) ||
            (!block && dma(d, result + first * 4u, half + OUT, width * 4u, 1)) ||
            ((first / COLS & 7u) == 7 && queue_flush(d)))
            return -1;
    }
    if (block && dma(d, result, OUT, p->n * 4u, 1))
        return -1;
    return host_read_as(d, result, out, p->n * 4u, p->n == QWEN_VOCAB ? VALENCE_READ_HEAD :
                        p->n == QWEN_INTER ? VALENCE_READ_GATE_UP :
                        p->k == QWEN_INTER ? VALENCE_READ_DOWN : p->bias ? VALENCE_READ_QKV : VALENCE_READ_O);
}

static int p21a_select(c11b_z15 *d, const qwen_reference *m)
{
    const char *option = getenv("YSYX_P21A_EPILOGUE");
    const char *mode = getenv("YSYX_EXEC_MODE");
    const int force = option && !strcmp(option, "on");
    if (option && !force && strcmp(option, "auto") && strcmp(option, "off"))
        return -1;
    if (option && !strcmp(option, "off"))
        return 0;
    if (!force && mode && strcmp(mode, "auto"))
        return 0;
    uint32_t caps = d->capabilities;
    if (force && d->target == VALENCE_P17 && !d->cmdq && rd(d, Z15_CAP_FLAGS, &caps))
        return -1;
    if (d->target == VALENCE_P17 &&
        (caps & Z15_CAP_P21A_EPILOGUE) && c21_qwen_compatible(m))
        return 1;
    if (force)
        fputs("P21A_UNSUPPORTED: need CAP_FLAGS[9] and S3-H2 G64 KV8\n", stderr);
    return force ? -1 : 0;
}
