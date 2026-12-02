/* Gen2 numerical candidate. The frozen document does not define SFU coefficients. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { D = 128, TAPS = 4, LAYERS = 48, STEPS = 8192 };
typedef struct {
    float s[D][D], conv[TAPS][3][D];
    unsigned cursor, kv_tail;
    uint32_t kv_pages[STEPS + 8];
} state;
typedef struct { float input[3][D], gate[D], alpha, beta; uint32_t kv_key; } token;
typedef struct { float w[TAPS][3][D], norm[D]; } parameters;

static uint32_t bits(float x)
{
    uint32_t w;
    memcpy(&w, &x, sizeof w);
    return w;
}
static float real(uint32_t w)
{
    float x;
    memcpy(&x, &w, sizeof x);
    return x;
}
static float bf16(float x)
{
    const uint32_t w = bits(x);
    if ((w & 0x7f800000u) == 0x7f800000u) {
        return real((w & 0x007fffffu) ? (w & 0xffff0000u) | 0x00400000u : w);
    }
    return real((w + 0x7fffu + ((w >> 16) & 1u)) & 0xffff0000u);
}
static float exp_candidate(float x)
{
    if (x < -32.0f)
        return 0.0f;
    if (x > 32.0f)
        x = 32.0f;
    const float y = x * 1.4426950408889634f;
    const int n = (int)(y + (y < 0 ? -0.5f : 0.5f));
    const float r = x - (float)n * 0.6931471805599453f;
    const float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r *
                    (0.041666668f + r * (0.008333334f + r * 0.0013888889f)))));
    return real((uint32_t)(n + 127) << 23) * p;
}
static float silu(float x) { return x / (1.0f + exp_candidate(-x)); }

static float inv_root(float x)
{
    float y = real(0x5f375a86u - (bits(x) >> 1));
    for (unsigned i = 0; i < 4; ++i)
        y = y * (1.5f - (0.5f * x) * (y * y));
    return y;
}

static float dot(const float *a, const float *b)
{
    float v[D];
    for (unsigned i = 0; i < D; ++i)
        v[i] = a[i] * b[i];
    for (unsigned width = D / 2; width; width /= 2)
        for (unsigned i = 0; i < width; ++i)
            v[i] = v[i] + v[i + width];
    return v[0];
}

static void normalize(float *x)
{
    const float scale = inv_root(dot(x,x) + 1e-6f);
    for (unsigned i = 0; i < D; ++i)
        x[i] = x[i] * scale;
}

static void step(state *m, const parameters *p, const token *x, unsigned narrow, float *o)
{
    float qkv[3][D];
    memcpy(m->conv[m->cursor], x->input, sizeof x->input);
    for (unsigned j = 0; j < 3; ++j)
        for (unsigned i = 0; i < D; ++i) {
            float sum = 0.0f;
            for (unsigned t = 0; t < TAPS; ++t)
                sum += m->conv[(m->cursor + TAPS - t) % TAPS][j][i] * p->w[t][j][i];
            qkv[j][i] = silu(sum);
        }
    m->cursor = (m->cursor + 1) % TAPS;
    normalize(qkv[0]);
    normalize(qkv[1]);
    const float *q = qkv[0], *k = qkv[1], *v = qkv[2];
    for (unsigned i = 0; i < D; ++i) {
        float *row = m->s[i];
        const float u = dot(row, k);
        const float delta = x->beta * (v[i] - x->alpha * u);
        for (unsigned j = 0; j < D; ++j)
            row[j] = x->alpha * row[j] + delta * k[j];
        o[i] = dot(row, q);
        if (narrow)
            for (unsigned j = 0; j < D; ++j)
                row[j] = bf16(row[j]);
    }
    const float r = inv_root(dot(o,o) * (1.0f / D) + 1e-6f);
    for (unsigned i = 0; i < D; ++i)
        o[i] = ((o[i] * r) * p->norm[i]) * silu(x->gate[i]);
    m->kv_pages[m->kv_tail++] = x->kv_key;
}

typedef struct { state *bank[2]; unsigned active; } session;
static void verify(session *tx, const parameters *p, const token *xs, unsigned m,
                   unsigned narrow, float results[8][D])
{
    state *scratch = tx->bank[tx->active ^ 1u];
    const state *committed = tx->bank[tx->active];
    memcpy(scratch, committed, sizeof *scratch);
    for (unsigned i = 0; i < m; ++i)
        step(scratch, p, xs + i, narrow, results[i]);
}
static void commit(session *tx, const parameters *p, const token *xs,
                   unsigned m, unsigned prefix, unsigned narrow)
{
    if (!prefix)
        return;
    state *scratch = tx->bank[tx->active ^ 1u];
    if (prefix < m) {
        float tmp[D];
        memcpy(scratch, tx->bank[tx->active], sizeof *scratch);
        for (unsigned i = 0; i < prefix; ++i)
            step(scratch, p, xs + i, narrow, tmp);
    }
    tx->active ^= 1u; /* single publication point for state, conv cursor and KV tail */
}

static uint32_t rng = 20261202u;
static float rand_signed(void)
{
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return (float)(rng >> 8) * (1.0f / 8388608.0f) - 1.0f;
}
static void make_token(token *x, unsigned i, unsigned layer)
{
    const int persistent = layer % 3 == 2;
    const float decay = layer % 3 == 0 ? 0.94f : persistent ? 0.99995f : 0.995f;
    for (unsigned j = 0; j < D; ++j) {
        for (unsigned k = 0; k < 3; ++k) {
            const float n = rand_signed() + rand_signed() + rand_signed();
            const float a = persistent && k == 1 ? 0.90f : 0.2f;
            x->input[k][j] = a * ((j & 1) ? -1.0f : 1.0f) + (1.0f - a) * n;
        }
        x->gate[j] = rand_signed() * 4.0f;
    }
    x->alpha = decay - (0.5f + 0.5f * rand_signed()) * (persistent ? 0.00001f : 0.002f);
    x->beta = (0.5f + 0.5f * rand_signed()) * 0.85f + 0.05f;
    x->kv_key = i + 1;
}

static int check_prefix(const state *base, const parameters *p, const token *xs, unsigned narrow)
{
    state banks[2], expected;
    float want[8][D], got[8][D];
    for (unsigned m = 4; m <= 8; m *= 2) {
        memcpy(&expected, base, sizeof expected);
        for (unsigned j = 0; j <= m; ++j) {
            memcpy(&banks[0], base, sizeof *base);
            session tx = {{&banks[0], &banks[1]}, 0};
            verify(&tx, p, xs, m, narrow, got);
            if (memcmp(tx.bank[tx.active], base, sizeof *base))
                return 0;
            if (j)
                step(&expected, p, xs + j - 1, narrow, want[j-1]);
            commit(&tx, p, xs, m, j, narrow);
            if (memcmp(tx.bank[tx.active], &expected, sizeof expected) ||
                memcmp(got, want, (size_t)j * sizeof *want))
                return 0;
        }
    }
    return 1;
}

static int check_writeback_only(const state *base, const parameters *p, const token *xs)
{
    state batched = *base, sequential = *base;
    float temp[D];
    for (unsigned i = 0; i < 8; ++i) {
        step(&sequential, p, xs + i, 1, temp);
        step(&batched, p, xs + i, 0, temp);
    }
    for (unsigned i = 0; i < D; ++i)
        for (unsigned j = 0; j < D; ++j)
            batched.s[i][j] = bf16(batched.s[i][j]);
    return memcmp(batched.s, sequential.s, sizeof batched.s) != 0;
}

static void comparison(const float *ref, const float *test, size_t count, double result[3])
{
    double error = 0, scale = 0, xy = 0, yy = 0;
    float peak = 0;
    for (size_t i = 0; i < count; ++i) {
        const double d = (double)ref[i] - test[i];
        const double m = d < 0 ? -d : d;
        if (peak < m)
            peak = (float)m;
        error += d*d;
        scale += (double)ref[i]*ref[i];
        yy += (double)test[i]*test[i];
        xy += (double)ref[i]*test[i];
    }
    result[0] = peak;
    result[1] = (double)(1.0f / inv_root((float)(error / (scale + 1e-30))));
    result[2] = xy * inv_root((float)scale) * inv_root((float)yy);
    if (error == 0)
        result[1] = 0;
}

int main(int argc, char **argv)
{
    if (argc != 2)
        return 2;
    FILE *csv = fopen(argv[1], "w");
    if (!csv)
        return 2;
    fprintf(csv, "layer,position,profile,state_max_abs,state_rel_l2,state_cosine,output_max_abs,output_rel_l2,output_cosine\n");
    unsigned writeback_diverged = 0;
    for (unsigned layer = 0; layer < LAYERS; ++layer) {
        parameters p;
        for (unsigned d = 0; d < D; ++d) {
            p.norm[d] = 1.0f + 0.1f * rand_signed();
            for (unsigned h = 0; h < 3; ++h)
                for (unsigned t = 0; t < TAPS; ++t)
                    p.w[t][h][d] = (t == 0 ? 0.75f : 0.13f) + 0.09f * rand_signed();
        }
        state full = {0}, reduced = {0};
        float f[D], b[D];
        for (unsigned i = 0; i < STEPS; ++i) {
            token t;
            make_token(&t, i, layer);
            step(&full, &p, &t, 0, f);
            step(&reduced, &p, &t, 1, b);
            if ((i + 1) % 2048 == 0) {
                double sd[3], od[3];
                comparison(full.s[0], reduced.s[0], D * D, sd);
                comparison(f, b, D, od);
                fprintf(csv, "%u,%u,%u,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n",
                        layer, i + 1, layer % 3, sd[0], sd[1], sd[2], od[0], od[1], od[2]);
                token draft[8];
                for (unsigned j = 0; j < 8; ++j)
                    make_token(draft + j, i + j + 1, layer);
                writeback_diverged += check_writeback_only(&reduced, &p, draft);
                if (!check_prefix(&full, &p, draft, 0) || !check_prefix(&reduced, &p, draft, 1))
                    return 1;
            }
        }
        fflush(csv);
    }
    if (fclose(csv))
        return 2;
    puts("DN_PREFIX_PASS 48 layers × 4 positions × 2 formats × 14 prefix cases = 5376");
    printf("BF16_ROUND_ONLY_ON_WRITEBACK_DIVERGED %u/192\n", writeback_diverged);
    return 0;
}
