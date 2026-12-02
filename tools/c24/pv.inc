/* Experimental PV only. QK, KV8, LUT, denominator and output Q16 stay unchanged. */
static void pv_int8(const uint8_t *cache, unsigned valid, unsigned group, unsigned dim,
                    const uint32_t *coeff, uint64_t total, unsigned block, int32_t *out)
{
    const unsigned record = dim + 4;
    const size_t stride = 4 * record;
    double mix[128] = {0};
    for (unsigned first = 0; first < valid; first += block) {
        const unsigned end = valid - first < block ? valid : first + block;
        uint64_t gain[C24_MAX_CONTEXT], peak = 0;
        for (unsigned j = first; j < end; ++j) {
            const uint8_t *v = cache + j * stride + (2 + group) * record;
            gain[j-first] = (uint64_t)coeff[j] * u32(v + dim);
            if (gain[j-first] > peak)
                peak = gain[j-first];
        }
        if (!peak)
            continue;
        int32_t dots[128] = {0};
        for (unsigned j = first; j < end; ++j) {
            const uint8_t *v = cache + j * stride + (2 + group) * record;
            /* Round half up. gain <= peak and 8192*127*128 fits in s32. */
            const int p = (int)((gain[j-first] * 127 + peak / 2) / peak);
            for (unsigned d = 0; d < dim; ++d)
                dots[d] += p * signed_byte(v[d]);
        }
        const double step = (double)peak / (127.0 * (double)total);
        for (unsigned d = 0; d < dim; ++d)
            mix[d] += dots[d] * step;
    }
    for (unsigned d = 0; d < dim; ++d)
        out[d] = clamp((int64_t)(mix[d] + (mix[d] < 0 ? -0.5 : 0.5)));
}
