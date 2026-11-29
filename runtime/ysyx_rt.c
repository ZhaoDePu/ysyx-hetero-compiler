#define _POSIX_C_SOURCE 200809L
#include "c10_session_core.h"
#include "z15_regs.h"
#include "z15_cmdq.h"
#include "z15_dualhp.h"

#include <inttypes.h>
#include <sched.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { HEADER = 32, NSECTION = 7, DIRECTORY = 16, POLL_LIMIT = 1000000 };
enum { STRINGS, SYMBOLS, DATA, INITIAL, STAGES, MOVES, COMMANDS };
enum { GPU = 1, NPU = 2, VPU = 3 };
enum { LAUNCH = 1, WAIT_STAGE = 2, DMA = 3, WAIT_DMA = 4, KV_YIELD = 5 };
enum { DMA_LOAD = 1, DMA_STORE = 2 };

typedef struct {
    const uint8_t *bytes;
    uint32_t count, length;
} section_t;

struct ysyx_program {
    uint32_t target, capacity, kv_steps;
    section_t sections[NSECTION];
};

static uint32_t u32(const uint8_t *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static uint32_t get(const uint8_t *p, unsigned i)
{
    return u32(p + 4u * i);
}

static int fail(const char **error, const char *message)
{
    if (error)
        *error = message;
    return -1;
}

static int region(uint32_t at, uint64_t n, uint32_t limit)
{
    return at <= limit && n <= limit - at;
}

static uint32_t crc32(const uint8_t *bytes, size_t size)
{
    uint32_t table[256], crc = UINT32_MAX;
    for (unsigned i = 0; i < 256; ++i) {
        uint32_t v = i;
        for (unsigned j = 0; j < 8; ++j)
            v = v & 1u ? (v >> 1) ^ UINT32_C(0xedb88320) : v >> 1;
        table[i] = v;
    }
    for (size_t i = 0; i < size; ++i) {
        uint8_t c = i >= 16 && i < 20 ? 0 : bytes[i];
        crc = (crc >> 8) ^ table[(crc ^ c) & 255u];
    }
    return ~crc;
}

static const uint8_t *record(const ysyx_program_t *p, unsigned section, size_t i)
{
    static const unsigned strides[NSECTION] = {1, 48, 1, 16, 32, 24, 16};
    return p->sections[section].bytes + strides[section] * i;
}

static int valid_name(const ysyx_program_t *p, uint32_t at, uint32_t n)
{
    const section_t *s = &p->sections[STRINGS];
    return n && n <= INT32_MAX && region(at, n, s->length) && !memchr(s->bytes + at, 0, n);
}

uint32_t ysyx_program_target(const ysyx_program_t *p)
{
    return p->target;
}

size_t ysyx_program_symbol_count(const ysyx_program_t *p)
{
    return p->sections[SYMBOLS].count;
}

int ysyx_program_symbol(const ysyx_program_t *p, size_t i, ysyx_symbol_t *v)
{
    if (i >= p->sections[SYMBOLS].count)
        return -1;
    const uint8_t *r = record(p, SYMBOLS, i);
    v->name = (const char *)(p->sections[STRINGS].bytes + get(r, 0));
    v->name_bytes = get(r, 1);
    v->flags = get(r, 2);
    v->dtype = get(r, 3);
    v->rank = get(r, 4);
    for (unsigned d = 0; d < 4; ++d)
        v->dims[d] = get(r, 5 + d);
    v->ddr_offset = get(r, 9);
    v->bytes = get(r, 10);
    return 0;
}

int ysyx_find_symbol(const ysyx_program_t *p, const char *name, uint32_t flags, ysyx_symbol_t *v)
{
    const size_t length = strlen(name);
    for (size_t i = 0; i < p->sections[SYMBOLS].count; ++i) {
        if (ysyx_program_symbol(p, i, v))
            return -1;
        if ((v->flags & flags) == flags && v->name_bytes == length && !memcmp(name, v->name, length))
            return 0;
    }
    return -1;
}

static int valid_symbols(const ysyx_program_t *p)
{
    static const uint8_t width[] = {0, 1, 1, 4, 8, 2, 2};
    for (size_t i = 0; i < p->sections[SYMBOLS].count; ++i) {
        const uint8_t *r = record(p, SYMBOLS, i);
        unsigned flags = get(r, 2), type = get(r, 3), rank = get(r, 4);
        if (!valid_name(p, get(r, 0), get(r, 1)) || flags > 7 || !(flags & 3) ||
            ((flags & YSYX_REQUIRED) && !(flags & YSYX_INPUT)) ||
            !rank || rank > 4 || !type || type >= sizeof(width) ||
            !get(r, 10) || get(r, 11) || !region(get(r, 9), get(r, 10), Z15_POOL_SIZE))
            return 0;
        uint32_t n = width[type];
        for (unsigned d = 0; d < 4; ++d) {
            uint32_t dim = get(r, 5 + d);
            if (d >= rank) {
                if (dim)
                    return 0;
            } else {
                if (!dim || n > get(r, 10) / dim)
                    return 0;
                n *= dim;
            }
        }
        if (n != get(r, 10))
            return 0;
        for (size_t j = 0; j < i; ++j) {
            const uint8_t *q = record(p, SYMBOLS, j);
            if (get(r, 1) == get(q, 1) &&
                !memcmp(p->sections[STRINGS].bytes + get(r, 0),
                        p->sections[STRINGS].bytes + get(q, 0), get(r, 1)))
                return 0;
        }
    }
    return 1;
}

static int allowed_tensor_register(uint32_t reg)
{
    return !(reg & 3u) && ((reg >= Z15_NPU_DIMS && reg <= Z15_ATTN_POSITION) ||
                          (reg >= Z15_EW_A && reg <= Z15_ACTIVATION));
}

static uint64_t reg_bit(unsigned reg)
{
    return UINT64_C(1) << (reg / 4u);
}

static int tensor_field(const uint32_t *cfg, uint64_t present, unsigned reg, uint32_t mask)
{
    return (present & reg_bit(reg)) && !(cfg[reg / 4u] & ~mask);
}

static int tensor_extent(uint32_t base, uint32_t count, uint32_t zone)
{
    return count && (base >> 20) == zone && region(base, count, (zone + 1u) * Z15_HALF_BYTES);
}

static int spans_intersect(uint32_t a, uint32_t n, uint32_t b, uint32_t m)
{
    return (uint64_t)a < (uint64_t)b + m && (uint64_t)b < (uint64_t)a + n;
}

static uint32_t round_word(uint32_t n)
{
    return (n + 3u) & ~3u;
}

static int valid_attention(const uint32_t *cfg, uint64_t present, uint32_t zone)
{
    if (!tensor_field(cfg, present, Z15_NPU_DIMS, 0x01ff01ffu) ||
        !tensor_field(cfg, present, Z15_NPU_K, 0x01ff01ffu) ||
        !tensor_field(cfg, present, Z15_ATTN_CONTROL, 0x01f1ff07u) ||
        !tensor_field(cfg, present, Z15_ATTN_POSITION, 511u))
        return 0;
    const uint32_t dims = cfg[Z15_NPU_DIMS / 4u], depth = cfg[Z15_NPU_K / 4u];
    const uint32_t ctl = cfg[Z15_ATTN_CONTROL / 4u], pos = cfg[Z15_ATTN_POSITION / 4u];
    const uint32_t keys = dims & 511u, feature = depth & 511u, values = dims >> 16;
    const uint32_t queries = ctl & 2u ? (ctl >> 8) & 511u : keys;
    const uint32_t tile = depth >> 16;
    if (!keys || keys > 128 || !queries || ((ctl & 2u) && pos + queries > keys) ||
        !feature || !values || (tile != 16 && tile != 32 && tile != 64 && tile != 128))
        return 0;
    const unsigned fields[] = {Z15_NPU_A, Z15_NPU_B, Z15_ATTN_V, Z15_ATTN_SCORES, Z15_ATTN_P, Z15_NPU_C};
    const uint32_t extents[] = {queries * round_word(feature), keys * round_word(feature),
                                values * round_word(keys), 4u * queries * keys,
                                queries * round_word(keys),
                                queries * (ctl & 4u ? round_word(values) : 4u * values)};
    uint32_t end = zone * Z15_HALF_BYTES;
    for (size_t i = 0; i < sizeof(fields) / sizeof(fields[0]); ++i) {
        const uint32_t base = cfg[fields[i] / 4u];
        if (base < end || !tensor_extent(base, extents[i], zone))
            return 0;
        end = base + extents[i];
    }
    return 1;
}

static int valid_ewise(const uint32_t *cfg, uint64_t present, uint32_t zone)
{
    if (!tensor_field(cfg, present, Z15_EW_FLAGS, 0x1fffff1fu))
        return 0;
    const uint32_t flags = cfg[Z15_EW_FLAGS / 4u], op = flags & 15u;
    const uint32_t a = cfg[Z15_EW_A / 4u], b = cfg[Z15_EW_B / 4u], c = cfg[Z15_EW_C / 4u];
    uint32_t na, nb = 0, nc;
    if (op == 7u || op == 9u || op == 12u) {
        if (!tensor_field(cfg, present, Z15_EW_SHAPE, 0x03ff03ffu) ||
            !tensor_field(cfg, present, Z15_EW_CHANNELS, 0x03ff03ffu))
            return 0;
        const uint32_t rows = cfg[Z15_EW_SHAPE / 4u] & 1023u;
        const uint32_t dim = cfg[Z15_EW_CHANNELS / 4u] & 1023u;
        if (op == 7u) {
            if (!tensor_field(cfg, present, Z15_EW_EPS, 0xffffffu) || (dim & 3u))
                return 0;
            na = nc = rows * dim;
            nb = dim;
        } else if (op == 9u) {
            const uint32_t stride = cfg[Z15_EW_CHANNELS / 4u] >> 16;
            if (!rows || !dim || stride < rows)
                return 0;
            /* The last written byte is C[(cols - 1) * stride + rows - 1]. */
            na = rows * dim;
            nc = (dim - 1u) * stride + rows;
        } else {
            const uint32_t keys = cfg[Z15_EW_SHAPE / 4u] >> 16;
            if (rows > 511 || keys > 128 || dim > 511 || ((flags & 0x100u) && dim + rows > keys) ||
                (flags & 0x00fffc00u))
                return 0;
            na = 4u * rows * keys;
            nc = rows * round_word(keys);
        }
    } else if (op == 0u || op == 6u || op == 11u) {
        if (!tensor_field(cfg, present, Z15_EW_LENGTH, 0x003fffffu))
            return 0;
        na = nc = cfg[Z15_EW_LENGTH / 4u];
        nb = op == 11u ? 0 : na;
    } else {
        /* Legacy native elementwise commands retain device geometry checks. */
        return op <= 12u;
    }
    return tensor_extent(a, na, zone) && tensor_extent(c, nc, zone) &&
           !spans_intersect(a, na, c, nc) &&
           (!nb || (tensor_extent(b, nb, zone) && !spans_intersect(b, nb, c, nc)));
}

static int valid_tensor_bases(const uint32_t *cfg, uint64_t present, uint32_t action, uint32_t zone)
{
    unsigned bases[8];
    size_t count = 0;
    uint32_t addr_mask = (Z15_SCRATCH_SIZE - 1u) & ~3u;
    if (action == Z15_START_EW) {
        const uint32_t op = cfg[Z15_EW_FLAGS / 4u] & 15u;
        if (op == 9u)
            addr_mask = Z15_SCRATCH_SIZE - 1u; /* Strided transpose uses byte lanes. */
        bases[count++] = Z15_EW_A;
        bases[count++] = Z15_EW_C;
        if (op == 0u || op == 1u || op == 6u || op == 7u || op == 10u)
            bases[count++] = Z15_EW_B;
        if (op == 2u)
            bases[count++] = Z15_EW_D;
    } else {
        bases[count++] = Z15_NPU_A;
        bases[count++] = Z15_NPU_B;
        bases[count++] = Z15_NPU_C;
        if (action == Z15_START_ATTN) {
            bases[count++] = Z15_ATTN_V;
            bases[count++] = Z15_ATTN_SCORES;
            bases[count++] = Z15_ATTN_P;
        } else {
            const uint32_t flags = cfg[Z15_NPU_FLAGS / 4u];
            const uint32_t dimensions = cfg[Z15_NPU_K / 4u];
            if (!(present & reg_bit(Z15_NPU_FLAGS)) || !(present & reg_bit(Z15_NPU_K)))
                return 0;
            if (flags & 2u)
                bases[count++] = Z15_NPU_BIAS;
            if ((flags & (1u << 17)) && (dimensions & 511u) > ((dimensions >> 16) & 511u))
                bases[count++] = Z15_NPU_PARTIAL;
        }
    }
    for (size_t i = 0; i < count; ++i) {
        if (!tensor_field(cfg, present, bases[i], addr_mask) ||
            (cfg[bases[i] / 4u] >> 20) != zone)
            return 0;
    }
    if (action == Z15_START_ATTN)
        return valid_attention(cfg, present, zone);
    if (action == Z15_START_EW)
        return valid_ewise(cfg, present, zone);
    return 1;
}

/* Target 5 uses explicit 64 KiB offsets and a host adapter for the A3
 * vector launch port. The portable loader validates its descriptors. */
enum { ASIC_IP_V3_TARGET = 5, ASIC_IP_V3_BYTES = 65536, ASIC_IP_V3_WORDS = 32 };

static int valid_ip_span(const uint8_t *r, unsigned rank, unsigned type,
                         unsigned shape, uint32_t address, uint32_t *size)
{
    static const unsigned width[] = {0, 1, 1, 4};
    if (!rank || rank > 4 || !type || type > 3 || (address & 7u))
        return 0;
    uint32_t bytes = width[type];
    for (unsigned i = 0; i < 4; ++i) {
        const uint32_t dim = get(r, shape + i);
        if ((i >= rank && dim) || (i < rank && (!dim || bytes > ASIC_IP_V3_BYTES / dim)))
            return 0;
        if (i < rank)
            bytes *= dim;
    }
    *size = bytes;
    return region(address, bytes, ASIC_IP_V3_BYTES);
}

static int ip_overlap(uint32_t a, uint32_t n, uint32_t b, uint32_t m)
{
    return a < b + m && b < a + n;
}

static int valid_ip_stage(const uint8_t *r, uint32_t words, uint32_t engine)
{
    if (words != ASIC_IP_V3_WORDS || get(r, 0) != UINT32_C(0x33565049))
        return 0;
    const uint32_t op = get(r, 1);
    if (op < 1 || op > 14 || engine != (op <= 2 ? NPU : VPU))
        return 0;
    static const unsigned allowed_flags[] = {0, 3, 1, 17, 1, 9, 1, 5, 1, 3, 1, 0, 12, 1, 0};
    if (get(r, 2) & ~allowed_flags[op])
        return 0;
    const uint32_t a = get(r, 6), b = get(r, 7), c = get(r, 8), bias = get(r, 9);
    uint32_t alen = 0, blen = 0, clen = 0;
    if (!valid_ip_span(r, get(r, 3), get(r, 10), 13, a, &alen) ||
        !valid_ip_span(r, get(r, 5), get(r, 12), 21, c, &clen) ||
        ip_overlap(a, alen, c, clen))
        return 0;
    if (op <= 2 || op == 9 || op == 10 || op == 11 || op == 14) {
        if (!valid_ip_span(r, get(r, 4), get(r, 11), 17, b, &blen) ||
            ip_overlap(b, blen, c, clen))
            return 0;
    } else if (b != UINT32_MAX || get(r, 4) || get(r, 11) ||
               get(r, 17) || get(r, 18) || get(r, 19) || get(r, 20)) {
        return 0;
    }
    if (bias != UINT32_MAX) {
        const uint32_t channels = get(r, 20 + get(r, 5));
        if (op > 2 || (bias & 7u) || channels > ASIC_IP_V3_BYTES / 4u ||
            !region(bias, channels * 4u, ASIC_IP_V3_BYTES) ||
            ip_overlap(bias, channels * 4u, c, clen))
            return 0;
    }
    if (op < 11 && op != 3)
        return 1;

    const uint32_t arank = get(r, 3), atype = get(r, 10), ctype = get(r, 12);
    const uint32_t p0 = get(r, 25), p1 = get(r, 26), p2 = get(r, 27);
    if (arank != get(r, 5) || get(r, 30) || get(r, 31))
        return 0;
    for (unsigned i = 0; i < arank; ++i)
        if (get(r, 13 + i) != get(r, 21 + i))
            return 0;
    if (op == 3) {
        return p1 <= 31u && ((get(r, 2) & 16u) ?
            p2 > 0 && p2 <= UINT32_C(0x80000000) : p2 == (UINT32_C(1) << p1));
    }
    if (get(r, 28) || get(r, 29))
        return 0;
    if (op == 13) {
        return atype <= 2 && ctype <= 2 && !p1 && !p2 && !(p0 & 7u) &&
               region(p0, 256u, ASIC_IP_V3_BYTES) &&
               !ip_overlap(a, alen, p0, 256u) && !ip_overlap(c, clen, p0, 256u);
    }
    if (op == 14) {
        if (atype != 1 || get(r, 11) != 1 || ctype != 1 ||
            arank != get(r, 4) || p0 > 65535u || p1 > 31u || p2)
            return 0;
        for (unsigned i = 0; i < arank; ++i)
            if (get(r, 13 + i) != get(r, 17 + i))
                return 0;
        return 1;
    }
    const uint32_t rows = get(r, 13), columns = get(r, 14);
    if (arank != 2u || (columns & 3u))
        return 0;
    if (op == 11) {
        return atype == 1 && get(r, 11) == 1 && ctype == 1 && get(r, 4) == 1 &&
               get(r, 17) == columns && rows <= 1023u && columns <= 1020u &&
               p0 <= 65535u && p1 <= 0xffffffu && p2 <= 31u;
    }
    return atype == 3 && ctype == 2 && rows <= 511u && columns <= 128u && p0 <= 31u && !p2 &&
           ((get(r, 2) & 4u) ? (rows <= columns && p1 <= columns - rows) : !p1);
}

static int valid_stage(const ysyx_program_t *p, const uint8_t *s)
{
    uint32_t engine = get(s, 2), data = get(s, 3), words = get(s, 4);
    uint32_t aux = get(s, 5), jobs = get(s, 6);
    const section_t *payload = &p->sections[DATA];
    if (!valid_name(p, get(s, 0), get(s, 1)) || !words || get(s, 7) > 1 ||
        (data | aux) & 7u || !region(data, (uint64_t)words * 4u, payload->length) ||
        !region(aux, (uint64_t)jobs * 16u, payload->length))
        return 0;
    if (p->target == ASIC_IP_V3_TARGET && get(s, 7))
        return 0;
    if (engine == GPU) {
        if (!jobs || ((p->target <= 2u || p->target == ASIC_IP_V3_TARGET) &&
                      words > Z15_PROGRAM_BYTES / 4u))
            return 0;
        uint32_t page = get(payload->bytes + aux, 1) & 511u;
        for (uint32_t i = 0; i < jobs; ++i) {
            const uint8_t *j = payload->bytes + aux + 16u * i;
            uint32_t entry = get(j, 0), config = get(j, 1), threads = get(j, 2), warp = get(j, 3);
            if ((entry & 3u) || entry / 4u >= words || !threads)
                return 0;
            if ((p->target == YSYX_TARGET_Z15_BALANCED || p->target == 2u) &&
                (threads > (p->target == 2u ? 8u : 16u) || warp > 3 || config & UINT32_C(0xfc00fe00) ||
                 ((config >> 16) & 255u) != threads || (config >> 24) != warp ||
                 (config & 511u) != page || page / 256u != get(s, 7)))
                return 0;
            if (p->target == ASIC_IP_V3_TARGET && (threads > 255 || warp || config))
                return 0;
        }
        return 1;
    }
    if ((engine != NPU && engine != VPU) || jobs)
        return 0;
    if (p->target == ASIC_IP_V3_TARGET)
        return valid_ip_stage(payload->bytes + data, words, engine);
    if (p->target > 2)
        return words == 3;
    if (words & 1u)
        return 0;
    const uint8_t *regs = payload->bytes + data;
    uint32_t cfg[52] = {0};
    uint64_t present = 0;
    for (uint32_t i = 0; i < words; i += 2) {
        uint32_t reg = get(regs, i), value = get(regs, i + 1);
        if (i + 2 == words) {
            if (reg != Z15_CTRL ||
                (value != Z15_START_ATTN && value != (engine == VPU ? Z15_START_EW : Z15_START_NPU)) ||
                !valid_tensor_bases(cfg, present, value, get(s, 7)))
                return 0;
        } else if (reg == Z15_CTRL) {
            if (value == Z15_WRITE_SCALE && tensor_field(cfg, present, Z15_SCALE_INDEX, 0x1ffu) &&
                tensor_field(cfg, present, Z15_SCALE_DATA, 0x1fffffu)) {
                present &= ~(reg_bit(Z15_SCALE_INDEX) | reg_bit(Z15_SCALE_DATA));
            } else if (value == Z15_WRITE_ACT && tensor_field(cfg, present, Z15_ACTIVATION, 0xffffu)) {
                present &= ~reg_bit(Z15_ACTIVATION);
            } else {
                return 0;
            }
        } else if (!allowed_tensor_register(reg)) {
            return 0;
        } else {
            cfg[reg / 4u] = value;
            present |= reg_bit(reg);
        }
    }
    return 1;
}

static int validate_schedule(ysyx_program_t *p, const char **error)
{
    uint32_t active[2] = {UINT32_MAX, UINT32_MAX}, active_dma = UINT32_MAX;
    uint32_t nstage = p->sections[STAGES].count;
    uint8_t *launched = calloc(nstage ? nstage : 1u, 1);
    if (!launched)
        return fail(error, "out of memory while validating schedule");
    const char *wrong = NULL;
    int work_since_yield = 0;
    uint32_t last_op = 0;
    for (uint32_t i = 0; i < p->sections[COMMANDS].count; ++i) {
        const uint8_t *c = record(p, COMMANDS, i);
        uint32_t op = get(c, 0), index = get(c, 1);
        if (get(c, 2) || get(c, 3) || op < LAUNCH || op > KV_YIELD ||
            ((op == LAUNCH || op == WAIT_STAGE) && index >= nstage) ||
            (op == DMA && index >= p->sections[MOVES].count) || (op == WAIT_DMA && index)) {
            wrong = "malformed YHB scheduling instruction";
            break;
        }
        last_op = op;
        if (op == LAUNCH || op == DMA)
            work_since_yield = 1;
        if (op == KV_YIELD) {
            if (p->target != YSYX_TARGET_Z15_BALANCED || index != p->kv_steps || !work_since_yield ||
                active[0] != UINT32_MAX || active[1] != UINT32_MAX || active_dma != UINT32_MAX) {
                wrong = "invalid or undrained YHB KV checkpoint";
                break;
            }
            ++p->kv_steps;
            work_since_yield = 0;
        } else if (op == WAIT_DMA) {
            active_dma = UINT32_MAX;
        } else if (op == DMA) {
            const uint8_t *move = record(p, MOVES, index);
            if (p->target == YSYX_TARGET_Z15_BALANCED) {
                for (unsigned engine = 0; engine < 2; ++engine)
                    if (active[engine] != UINT32_MAX &&
                        get(record(p, STAGES, active[engine]), 7) == get(move, 2) >> 20)
                        wrong = "DMA launch lacks compute ownership fence";
            }
            active_dma = index;
        } else {
            const uint8_t *stage = record(p, STAGES, index);
            unsigned engine = get(stage, 2) == GPU ? 0 : 1;
            if (op == WAIT_STAGE) {
                if (!launched[index])
                    wrong = "YHB waits on a stage not yet launched";
                else if (active[engine] == index)
                    active[engine] = UINT32_MAX;
            } else {
                if (launched[index] || active[engine] != UINT32_MAX)
                    wrong = "duplicate or unfenced YHB engine launch";
                if (p->target == YSYX_TARGET_Z15_BALANCED) {
                    if (active[1u - engine] != UINT32_MAX &&
                        get(record(p, STAGES, active[1u - engine]), 7) == get(stage, 7))
                        wrong = "compute launch lacks ownership fence";
                    if (active_dma != UINT32_MAX &&
                        get(record(p, MOVES, active_dma), 2) >> 20 == get(stage, 7))
                        wrong = "compute launch lacks DMA ownership fence";
                }
                launched[index] = 1;
                active[engine] = index;
            }
        }
        if (wrong)
            break;
    }
    if (!wrong && p->kv_steps && last_op != KV_YIELD)
        wrong = "YHB KV schedule must end at a checkpoint";
    for (uint32_t i = 0; !wrong && i < nstage; ++i)
        if (!launched[i])
            wrong = "YHB stage has no launch";
    free(launched);
    return wrong ? fail(error, wrong) : 0;
}

int ysyx_program_open(const void *raw, size_t size, ysyx_program_t **out, const char **error)
{
    static const unsigned strides[NSECTION] = {1, 48, 1, 16, 32, 24, 16};
    const uint8_t *bytes = raw;
    if (!out)
        return fail(error, "missing program handle");
    *out = NULL;
    if (!raw || size < HEADER + NSECTION * DIRECTORY || size > Z15_POOL_SIZE ||
        memcmp(bytes, "YHB1", 4) || get(bytes, 1) != (HEADER << 16 | 1) || get(bytes, 3) != size ||
        get(bytes, 5) != NSECTION || get(bytes, 7) || !get(bytes, 2) || get(bytes, 2) > ASIC_IP_V3_TARGET ||
        !get(bytes, 6) || get(bytes, 6) > Z15_SCRATCH_SIZE ||
        (get(bytes, 2) == ASIC_IP_V3_TARGET && get(bytes, 6) != ASIC_IP_V3_BYTES))
        return fail(error, "invalid YHB1 header");
    if (crc32(bytes, size) != get(bytes, 4))
        return fail(error, "YHB CRC32 mismatch");

    ysyx_program_t p = {0};
    p.target = get(bytes, 2);
    p.capacity = get(bytes, 6);
    uint32_t end = HEADER + NSECTION * DIRECTORY;
    for (unsigned i = 0; i < NSECTION; ++i) {
        const uint8_t *r = bytes + HEADER + DIRECTORY * i;
        uint32_t at = get(r, 1), n = get(r, 2), count = get(r, 3);
        if (get(r, 0) != i + 1 || at & 7u || at < end || !region(at, n, (uint32_t)size) ||
            (uint64_t)count * strides[i] != n)
            return fail(error, "malformed YHB section table");
        p.sections[i] = (section_t){bytes + at, count, n};
        end = at + n;
    }
    if (end != size || !valid_symbols(&p))
        return fail(error, "invalid YHB symbols or trailing bytes");
    if (p.target == ASIC_IP_V3_TARGET) {
        if (p.sections[MOVES].count)
            return fail(error, "ASIC IP v3 does not expose DMA transfers");
        for (uint32_t i = 0; i < p.sections[SYMBOLS].count; ++i) {
            const uint8_t *r = record(&p, SYMBOLS, i);
            if (!region(get(r, 9), get(r, 10), p.capacity))
                return fail(error, "ASIC IP v3 symbol exceeds scratchpad");
        }
    }

    uint32_t last = 0;
    for (uint32_t i = 0; i < p.sections[INITIAL].count; ++i) {
        const uint8_t *r = record(&p, INITIAL, i);
        uint32_t at = get(r, 0), n = get(r, 1), data = get(r, 2);
        if (!n || at < last ||
            !region(at, n, p.target == ASIC_IP_V3_TARGET ? p.capacity : Z15_POOL_SIZE) || data & 7u ||
            !region(data, n, p.sections[DATA].length) || get(r, 3))
            return fail(error, "invalid YHB initial span");
        last = at + n;
    }
    for (uint32_t i = 0; i < p.sections[MOVES].count; ++i) {
        const uint8_t *r = record(&p, MOVES, i);
        uint32_t dir = get(r, 0), ddr = get(r, 1), scratch = get(r, 2), n = get(r, 3);
        if ((dir != DMA_LOAD && dir != DMA_STORE) || !n || (ddr | scratch | n) & 31u ||
            !region(ddr, n, Z15_POOL_SIZE) || !region(scratch, n, p.capacity) ||
            scratch >> 20 != (scratch + n - 1) >> 20 || (get(r, 4) & ~2u) || get(r, 5))
            return fail(error, "invalid YHB DMA extent");
    }
    for (uint32_t i = 0; i < p.sections[STAGES].count; ++i)
        if (!valid_stage(&p, record(&p, STAGES, i)))
            return fail(error, "invalid YHB native stage");
    if (validate_schedule(&p, error))
        return -1;
    *out = malloc(sizeof(p));
    if (!*out)
        return fail(error, "out of memory while opening YHB");
    **out = p;
    return 0;
}

void ysyx_program_close(ysyx_program_t *p)
{
    free(p);
}

typedef struct {
    const ysyx_program_t *program;
    const ysyx_hal_t *hal;
    FILE *trace;
    uint32_t pending[2], dma_index;
    uint64_t before[2], dma_start;
    ysyx_stats_t *stats;
    const uint8_t *gpu_code;
    size_t gpu_code_bytes;
    int gpu_upload_always, cooperative_poll, coalesce_dma;
    z15_cmdq_plan *queue;
    uint32_t scale_index, scale_data, activation;
    uint32_t scales[512], acts[256];
    uint64_t arm_reads, arm_writes, arm_actions;
} run_t;

static int read32(run_t *run, uint32_t reg, uint32_t *value)
{
    ++run->arm_reads;
    return run->hal->mmio_read32(run->hal->ctx, reg, value);
}

static int write32(run_t *run, uint32_t reg, uint32_t value)
{
    if (run->queue)
        return z15_cmdq_add(run->queue, CMDQ_WRITE, reg, value);
    ++run->arm_writes;
    run->arm_actions += reg == Z15_CTRL;
    return run->hal->mmio_write32(run->hal->ctx, reg, value);
}

static int read_error(run_t *run)
{
    uint32_t error;
    return read32(run, Z15_ERROR, &error) || error;
}

static int action(run_t *run, uint32_t bit)
{
    if (!(bit & Z15_ACTIONS) || (bit & ~Z15_ACTIONS) || (bit & (bit - 1u)))
        return -1;
    if (write32(run, Z15_CTRL, bit))
        return -1;
    return run->queue ? 0 : read_error(run);
}

static int read_counter(run_t *run, uint32_t reg, uint64_t *value)
{
    for (unsigned i = 0; i < 8; ++i) {
        uint32_t hi, lo, second;
        if (read32(run, reg + 4, &hi) || read32(run, reg, &lo) || read32(run, reg + 4, &second))
            return -1;
        if (hi == second) {
            *value = (uint64_t)hi << 32 | lo;
            return 0;
        }
    }
    return -1;
}

static int poll_status(run_t *run, uint32_t required, uint32_t busy)
{
    if (run->queue)
        return (required && z15_cmdq_add(run->queue, CMDQ_ONE, Z15_STATUS, required)) ||
               (busy && z15_cmdq_add(run->queue, CMDQ_ZERO, Z15_STATUS, busy));
    for (unsigned i = 0; i < POLL_LIMIT; ++i) {
        uint32_t value;
        if (read32(run, Z15_STATUS, &value) || value & Z15_HAS_ERROR || !(value & Z15_LOCKED))
            return -1;
        if ((value & required) == required && !(value & busy))
            return read_error(run);
        if (run->cooperative_poll && (i & 1023u) == 1023u)
            (void)sched_yield();
    }
    return -1;
}

static int wait_gpu_slot(run_t *run, uint32_t warp)
{
    if (run->queue)
        return z15_cmdq_add(run->queue, CMDQ_ZERO, Z15_GPU_SLOTS,
                            Z15_GPU_PENDING | (1u << warp));
    for (unsigned i = 0; i < POLL_LIMIT; ++i) {
        uint32_t value, status;
        if (read32(run, Z15_STATUS, &status) || !(status & Z15_LOCKED) || status & Z15_HAS_ERROR ||
            read32(run, Z15_GPU_SLOTS, &value) || value & Z15_GPU_SLOT_FAULTS)
            return -1;
        if (!(value & (Z15_GPU_PENDING | (1u << warp))))
            return 0;
        if (run->cooperative_poll && (i & 1023u) == 1023u)
            (void)sched_yield();
    }
    return -1;
}

static int launch_gpu(run_t *run, const uint8_t *stage, const uint8_t *words)
{
    if (poll_status(run, 0, Z15_GPU_BUSY))
        return -1;
    const uint32_t count = get(stage, 4);
    const size_t bytes = (size_t)count * 4u;
    /* Only this execution owns the idle instruction window. Recheck each
       image and forget the cache before every new frame or KV slice. */
    if (run->gpu_upload_always || bytes != run->gpu_code_bytes ||
        memcmp(run->gpu_code, words, bytes)) {
        if (run->queue) {
            if (z15_cmdq_image(run->queue, words, bytes))
                return -1;
        } else {
            for (uint32_t i = 0; i < count; ++i)
                if (write32(run, Z15_PROGRAM + 4u * i, get(words, i)))
                    return -1;
        }
        run->gpu_code = words;
        run->gpu_code_bytes = bytes;
    }
    const uint8_t *jobs = run->program->sections[DATA].bytes + get(stage, 5);
    uint32_t previous_page = UINT32_MAX;
    for (uint32_t i = 0; i < get(stage, 6); ++i) {
        const uint8_t *job = jobs + 16u * i;
        uint32_t config = get(job, 1), page = config & 511u;
        if (i && page != previous_page && poll_status(run, Z15_GPU_DONE, Z15_GPU_BUSY))
            return -1;
        if (wait_gpu_slot(run, get(job, 3)) || write32(run, Z15_GPU_PC, get(job, 0)) ||
            write32(run, Z15_GPU_JOB, config) || action(run, Z15_START_GPU))
            return -1;
        previous_page = page;
    }
    return 0;
}

static int queue_table_write(run_t *run, uint32_t reg, uint32_t value)
{
    switch (reg) {
    case Z15_SCALE_INDEX:
        run->scale_index = value;
        return 0;
    case Z15_SCALE_DATA:
        run->scale_data = value;
        return 0;
    case Z15_ACTIVATION:
        run->activation = value;
        return 0;
    default:
        break;
    }
    if (reg == Z15_CTRL && value == Z15_WRITE_SCALE) {
        const uint32_t i = run->scale_index;
        if (run->scales[i] == run->scale_data)
            return 0;
        run->scales[i] = run->scale_data;
        return write32(run, 0x1000u + i * 4u, run->scale_data);
    }
    if (reg == Z15_CTRL && value == Z15_WRITE_ACT) {
        const uint32_t i = run->activation & 255u, data = run->activation >> 8;
        if (run->acts[i] == data)
            return 0;
        run->acts[i] = data;
        return write32(run, 0x1c00u + i * 4u, data);
    }
    return reg == Z15_CTRL ? action(run, value) : write32(run, reg, value);
}

static int launch_stage(run_t *run, uint32_t index)
{
    const uint8_t *stage = record(run->program, STAGES, index);
    const uint8_t *words = run->program->sections[DATA].bytes + get(stage, 3);
    unsigned engine = get(stage, 2) == GPU ? 0 : 1;
    if (run->pending[engine] != UINT32_MAX)
        return -1;
    if (run->trace && read_counter(run, engine ? Z15_NPU_CYCLES : Z15_GPU_CYCLES, &run->before[engine]))
        return -1;
    if (engine == 0) {
        if (launch_gpu(run, stage, words))
            return -1;
    } else {
        if (poll_status(run, 0, Z15_NPU_BUSY))
            return -1;
        for (uint32_t i = 0; i < get(stage, 4); i += 2) {
            const uint32_t reg = get(words, i), value = get(words, i + 1);
            if (run->queue ? queue_table_write(run, reg, value) :
                             (reg == Z15_CTRL ? action(run, value) : write32(run, reg, value)))
                return -1;
        }
    }
    run->pending[engine] = index;
    return 0;
}

static int finish_stage(run_t *run, uint32_t index)
{
    const uint8_t *stage = record(run->program, STAGES, index);
    uint32_t unit = get(stage, 2);
    unsigned engine = unit == GPU ? 0 : 1;
    if (run->pending[engine] != index)
        return 0;
    uint64_t start = 0;
    if (run->trace && read_counter(run, Z15_WALL_CYCLES, &start))
        return -1;
    if (poll_status(run, engine ? Z15_NPU_DONE : Z15_GPU_DONE, engine ? Z15_NPU_BUSY : Z15_GPU_BUSY))
        return -1;
    if (run->trace) {
        uint64_t end, busy;
        if (read_counter(run, Z15_WALL_CYCLES, &end) ||
            read_counter(run, engine ? Z15_NPU_CYCLES : Z15_GPU_CYCLES, &busy))
            return -1;
        const char *name = (const char *)run->program->sections[STRINGS].bytes + get(stage, 0);
        fprintf(run->trace, "STAGE id=%" PRIu32 " name=%.*s engine=%s npu_domain_busy_ticks=%" PRIu64
                " fence_ticks=%" PRIu64 "\n", index, (int)get(stage, 1), name,
                unit == GPU ? "GPU" : unit == VPU ? "VPU" : "NPU",
                busy - run->before[engine], end - start);
    }
    run->pending[engine] = UINT32_MAX;
    return 0;
}

static int finish_dma(run_t *run)
{
    if (run->dma_index == UINT32_MAX)
        return 0;
    if (poll_status(run, Z15_DMA_DONE, Z15_DMA_BUSY))
        return -1;
    const uint8_t *move = record(run->program, MOVES, run->dma_index);
    if (!run->queue && get(move, 0) == DMA_STORE &&
        run->hal->cache_sync(run->hal->ctx, get(move, 1), get(move, 3), YSYX_SYNC_FOR_HOST))
        return -1;
    if (run->trace) {
        uint64_t end;
        if (read_counter(run, Z15_WALL_CYCLES, &end))
            return -1;
        fprintf(run->trace, "DMA direction=%s ddr=%" PRIu32 " scratch=%" PRIu32
                " bytes=%" PRIu32 " issue_to_fence_ticks=%" PRIu64 "\n",
                get(move, 0) == DMA_STORE ? "out" : "in", get(move, 1), get(move, 2),
                get(move, 3), end - run->dma_start);
    }
    run->dma_index = UINT32_MAX;
    return 0;
}

static int launch_dma(run_t *run, uint32_t index, uint32_t bytes)
{
    const uint8_t *move = record(run->program, MOVES, index);
    uint32_t out = get(move, 0) == DMA_STORE;
    if (finish_dma(run) || poll_status(run, 0, Z15_DMA_BUSY) ||
        (!run->queue && run->hal->cache_sync(run->hal->ctx, get(move, 1), get(move, 3), YSYX_SYNC_FOR_DEVICE)) ||
        (run->trace && read_counter(run, Z15_WALL_CYCLES, &run->dma_start)))
        return -1;
    if (write32(run, Z15_DMA_BASE, Z15_POOL_BASE) ||
        write32(run, Z15_DMA_OFFSET, get(move, 1)) ||
        write32(run, Z15_DMA_SCRATCH, get(move, 2)) ||
        write32(run, Z15_DMA_BYTES, bytes) ||
        write32(run, Z15_DMA_FLAGS, get(move, 4) | out) ||
        action(run, Z15_START_DMA))
        return -1;
    run->dma_index = index;
    ++run->stats->dma_operations;
    run->stats->dma_bytes += bytes;
    return 0;
}

static int validate_inputs(const ysyx_program_t *program, const ysyx_input_t *inputs, size_t count,
                           const char **error)
{
    for (size_t i = 0; i < count; ++i) {
        ysyx_symbol_t symbol;
        if (!inputs[i].name || !inputs[i].data ||
            ysyx_find_symbol(program, inputs[i].name, YSYX_INPUT, &symbol) ||
            symbol.bytes != inputs[i].size)
            return fail(error, "unknown input name or input byte count does not match bundle");
        for (size_t j = 0; j < i; ++j)
            if (!strcmp(inputs[i].name, inputs[j].name))
                return fail(error, "duplicate runtime input");
    }
    for (size_t i = 0; i < ysyx_program_symbol_count(program); ++i) {
        ysyx_symbol_t symbol;
        if (ysyx_program_symbol(program, i, &symbol))
            return fail(error, "invalid program symbol index");
        if (!(symbol.flags & YSYX_REQUIRED))
            continue;
        size_t k;
        for (k = 0; k < count; ++k)
            if (strlen(inputs[k].name) == symbol.name_bytes &&
                !memcmp(inputs[k].name, symbol.name, symbol.name_bytes))
                break;
        if (k == count)
            return fail(error, "required input tensor was not supplied");
    }
    return 0;
}

static int write_static(const ysyx_program_t *p, const ysyx_hal_t *hal, uint64_t *bytes)
{
    for (uint32_t i = 0; i < p->sections[INITIAL].count; ++i) {
        const uint8_t *r = record(p, INITIAL, i);
        if (hal->ddr_write(hal->ctx, get(r, 0), p->sections[DATA].bytes + get(r, 2), get(r, 1)) ||
            hal->cache_sync(hal->ctx, get(r, 0), get(r, 1), YSYX_SYNC_FOR_DEVICE))
            return -1;
        *bytes += get(r, 1);
    }
    return 0;
}

static int write_inputs(const ysyx_program_t *p, const ysyx_hal_t *hal,
                        const ysyx_input_t *inputs, size_t count, uint64_t *bytes)
{
    for (size_t i = 0; i < count; ++i) {
        ysyx_symbol_t symbol;
        if (ysyx_find_symbol(p, inputs[i].name, YSYX_INPUT, &symbol) ||
            hal->ddr_write(hal->ctx, symbol.ddr_offset, inputs[i].data, inputs[i].size) ||
            hal->cache_sync(hal->ctx, symbol.ddr_offset, inputs[i].size, YSYX_SYNC_FOR_DEVICE))
            return -1;
        *bytes += inputs[i].size;
    }
    return 0;
}

static int sample_telemetry(run_t *run, ysyx_stats_t *stats)
{
    return read_counter(run, Z15_WALL_CYCLES, &stats->wall_ticks) ||
           read_counter(run, Z15_NPU_CYCLES, &stats->npu_ticks) ||
           read_counter(run, Z15_GPU_CYCLES, &stats->gpu_ticks) ||
           read_counter(run, Z15_OVERLAP_CYCLES, &stats->npu_gpu_overlap_ticks);
}

static int compatible_hal(const ysyx_program_t *p, const ysyx_hal_t *hal, const char **error)
{
    if (!p || p->target != YSYX_TARGET_Z15_BALANCED || p->capacity != Z15_SCRATCH_SIZE)
        return fail(error, "this runtime executes only the frozen Z15 Balanced target");
    if (!hal || !hal->mmio_read32 || !hal->mmio_write32 || !hal->ddr_write || !hal->ddr_read ||
        !hal->cache_sync)
        return fail(error, "incomplete runtime HAL");
    return 0;
}

static int ready_and_idle(run_t *run)
{
    uint32_t magic, version;
    return read32(run, Z15_MAGIC, &magic) || magic != Z15_MAGIC_VALUE ||
           read32(run, Z15_VERSION, &version) || (version & Z15_VERSION_COMPAT_MASK) != Z15_VERSION_VALUE ||
           poll_status(run, 0, Z15_NPU_BUSY | Z15_GPU_BUSY | Z15_DMA_BUSY);
}

static int kv_segment_sparse(const ysyx_program_t *p, uint32_t first, uint32_t end);
static double monotonic_ms(void);

static int kv_auto(const ysyx_program_t *p)
{
    const char *mode = getenv("YSYX_EXEC_MODE");
    return p && p->kv_steps && (!mode || !strcmp(mode, "auto"));
}

static int kv_all_sparse(const ysyx_program_t *p)
{
    uint32_t first = 0;
    for (uint32_t i = 0; i < p->sections[COMMANDS].count; ++i) {
        if (get(record(p, COMMANDS, i), 0) != KV_YIELD)
            continue;
        if (!kv_segment_sparse(p, first, i))
            return 0;
        first = i + 1;
    }
    return first == p->sections[COMMANDS].count ||
           kv_segment_sparse(p, first, p->sections[COMMANDS].count);
}

int ysyx_program_dualhp_eligible(const ysyx_program_t *p)
{
    if (!p || (kv_auto(p) && kv_all_sparse(p)))
        return 0;
    for (uint32_t i = 0; i < p->sections[COMMANDS].count; ++i) {
        const uint8_t *command = record(p, COMMANDS, i);
        if (get(command, 0) == DMA &&
            get(record(p, MOVES, get(command, 1)), 3) >= Z15_DUAL_HP_MIN_BYTES)
            return 1;
    }
    return 0;
}

static int attach(const ysyx_program_t *p, const ysyx_hal_t *hal, const ysyx_input_t *inputs,
                  size_t count, int sparse_mmio, const char **error)
{
    const int timing = p && p->kv_steps && getenv("YSYX_KV_PREP_TIMING");
    const double begin = timing ? monotonic_ms() : 0;
    if (compatible_hal(p, hal, error))
        return -1;
    if (!inputs && count)
        return fail(error, "missing runtime inputs");
    if (validate_inputs(p, inputs, count, error))
        return -1;
    run_t run = {.program = p, .hal = hal};
    if (ready_and_idle(&run))
        return fail(error, "Z15 Balanced ABI absent, busy or reporting a sticky fault");
    const double base_done = timing ? monotonic_ms() : 0;
    const int mode = sparse_mmio ? 0 : z15_cmdq_select(hal);
    if (mode < 0)
        return fail(error, "Z15 firmware does not advertise Phase 18 CMDQ");
    if (mode && !z15_cmdq_idle(hal))
        return fail(error, "Z15 CMDQ is busy or reports a pending fault");
    const double select_done = timing ? monotonic_ms() : 0;
    uint64_t static_bytes = 0, input_bytes = 0;
    if (write_static(p, hal, &static_bytes))
        return fail(error, "DDR initial image or runtime input write failed");
    const double static_done = timing ? monotonic_ms() : 0;
    if (write_inputs(p, hal, inputs, count, &input_bytes))
        return fail(error, "DDR initial image or runtime input write failed");
    if (timing)
        fprintf(stderr, "KV_PREP sparse_mmio=%d cmdq_probe_skipped=%d base_ms=%.3f "
                "select_ms=%.3f static_ms=%.3f input_ms=%.3f static_bytes=%" PRIu64
                " input_bytes=%" PRIu64 "\n",
                sparse_mmio, sparse_mmio, base_done - begin, select_done - base_done,
                static_done - select_done, monotonic_ms() - static_done, static_bytes, input_bytes);
    return 0;
}

/* With no live compute owner, an adjacent move can use the same descriptor
   if only DMA fences separate the moves and both spans are contiguous. */
static uint32_t dma_extent(run_t *run, uint32_t index, uint32_t *i, uint32_t end)
{
    const ysyx_program_t *p = run->program;
    const uint8_t *first = record(p, MOVES, index);
    const uint32_t scratch = get(first, 2), ddr = get(first, 1);
    uint32_t bytes = get(first, 3);
    if (!run->coalesce_dma || run->pending[0] != UINT32_MAX || run->pending[1] != UINT32_MAX)
        return bytes;
    for (uint32_t n = *i + 1; n < end; ++n) {
        const uint8_t *command = record(p, COMMANDS, n);
        const uint32_t op = get(command, 0);
        if (op == WAIT_DMA)
            continue;
        if (op != DMA)
            break;
        const uint8_t *next = record(p, MOVES, get(command, 1));
        if (get(next, 0) != get(first, 0) || get(next, 4) != get(first, 4) ||
            get(next, 1) != ddr + bytes || get(next, 2) != scratch + bytes ||
            scratch / Z15_HALF_BYTES != (get(next, 2) + get(next, 3) - 1) / Z15_HALF_BYTES)
            break;
        bytes += get(next, 3);
        *i = n;
    }
    return bytes;
}

static int dispatch_range(run_t *run, uint32_t first, uint32_t end, const char **error)
{
    for (uint32_t i = first; i < end; ++i) {
        const uint8_t *command = record(run->program, COMMANDS, i);
        uint32_t index = get(command, 1);
        switch (get(command, 0)) {
        case LAUNCH:
            if (launch_stage(run, index))
                return fail(error, "compute descriptor or GPU program submission failed");
            break;
        case WAIT_STAGE:
            if (finish_stage(run, index))
                return fail(error, "compute fence timed out or hardware reported a fault");
            break;
        case DMA: {
            const uint32_t bytes = dma_extent(run, index, &i, end);
            if (launch_dma(run, index, bytes))
                return fail(error, "DMA submission failed");
            break;
        }
        case WAIT_DMA:
            if (finish_dma(run))
                return fail(error, "DMA fence timed out or hardware reported a fault");
            break;
        case KV_YIELD:
            /* The loader requires explicit fences before every checkpoint. */
            break;
        default:
            return fail(error, "invalid YHB opcode");
        }
    }
    for (unsigned i = 0; i < 2; ++i)
        if (run->pending[i] != UINT32_MAX && finish_stage(run, run->pending[i]))
            return fail(error, "final compute fence failed");
    return finish_dma(run) ? fail(error, "final DMA fence failed") : 0;
}

static uint32_t ddr_high_water(const ysyx_program_t *p)
{
    uint32_t high = 0;
    for (uint32_t i = 0; i < p->sections[SYMBOLS].count; ++i) {
        ysyx_symbol_t symbol;
        ysyx_program_symbol(p, i, &symbol);
        const uint32_t end = symbol.ddr_offset + symbol.bytes;
        if (high < end)
            high = end;
    }
    for (uint32_t i = 0; i < p->sections[INITIAL].count; ++i) {
        const uint8_t *initial = record(p, INITIAL, i);
        const uint32_t end = get(initial, 0) + get(initial, 1);
        if (high < end)
            high = end;
    }
    for (uint32_t i = 0; i < p->sections[MOVES].count; ++i) {
        const uint8_t *move = record(p, MOVES, i);
        const uint32_t end = get(move, 1) + get(move, 3);
        if (high < end)
            high = end;
    }
    return high;
}

static int record_range(const ysyx_program_t *p, z15_cmdq_plan **out, ysyx_stats_t *stats,
                        uint32_t first, uint32_t end, const char **error)
{
    z15_cmdq_plan *queue = z15_cmdq_create();
    if (!queue)
        return fail(error, "cannot allocate Z15 CMDQ recorder");
    const char *mode = getenv("YSYX_EXEC_MODE");
    run_t run = {.program = p, .stats = stats, .queue = queue,
                 .coalesce_dma = mode && !strcmp(mode, "p20a-coalesced"),
                 .pending = {UINT32_MAX, UINT32_MAX}, .dma_index = UINT32_MAX};
    for (unsigned i = 0; i < 512; ++i)
        run.scales[i] = UINT32_MAX;
    for (unsigned i = 0; i < 256; ++i)
        run.acts[i] = UINT32_MAX;
    if (dispatch_range(&run, first, end, error) || z15_cmdq_place(queue, ddr_high_water(p))) {
        z15_cmdq_destroy(queue);
        return fail(error, "cannot record or reserve disjoint DDR for Z15 CMDQ");
    }
    *out = queue;
    return 0;
}

static int execute_range(const ysyx_program_t *p, const ysyx_hal_t *hal, uint32_t first,
                         uint32_t end, ysyx_stats_t *stats, FILE *trace, const char **error,
                         int resident, z15_cmdq_plan *queue, const ysyx_stats_t *queued)
{
    memset(stats, 0, sizeof(*stats));
    const char *gpu_upload = getenv("YSYX_C8_GPU_UPLOAD");
    run_t run = {.program = p, .hal = hal, .trace = trace,
                 .pending = {UINT32_MAX, UINT32_MAX}, .dma_index = UINT32_MAX,
                 .stats = stats, .gpu_upload_always = gpu_upload && !strcmp(gpu_upload, "always"),
                 .cooperative_poll = resident && !hal->observe};
    ysyx_stats_t begin = {0};
    if (sample_telemetry(&run, &begin))
        return fail(error, "hardware counter read failed");
    if (hal->observe)
        hal->observe(hal->ctx, &begin.observed);

    if (queue) {
        z15_cmdq_stats batch;
        const int rc = z15_cmdq_run(queue, hal, &batch);
        FILE *report = trace ? trace : getenv("YSYX_CMDQ_STATS") ? stderr : NULL;
        if (report || rc)
            z15_cmdq_report(report ? report : stderr, &batch);
        if (rc)
            return fail(error, "Z15 CMDQ submission, timeout or device fault");
        stats->dma_operations = queued->dma_operations;
        stats->dma_bytes = queued->dma_bytes;
    } else if (dispatch_range(&run, first, end, error)) {
        return -1;
    }
    if (sample_telemetry(&run, stats) ||
        read32(&run, Z15_ERROR, &stats->abi_error))
        return fail(error, "final DMA fence or counter read failed");
    stats->invalid_dma_descriptors = !!(stats->abi_error & Z15_ERR_DMA_DESC);
    if (stats->abi_error)
        return fail(error, "Z15 reported a sticky fault at end of execution");
    if (resident && (stats->wall_ticks < begin.wall_ticks || stats->npu_ticks < begin.npu_ticks ||
                     stats->gpu_ticks < begin.gpu_ticks ||
                     stats->npu_gpu_overlap_ticks < begin.npu_gpu_overlap_ticks))
        return fail(error, "Z15 counters moved backwards during the resident frame");
    stats->wall_ticks -= begin.wall_ticks;
    stats->npu_ticks -= begin.npu_ticks;
    stats->gpu_ticks -= begin.gpu_ticks;
    stats->npu_gpu_overlap_ticks -= begin.npu_gpu_overlap_ticks;
    if (hal->observe) {
        stats->has_observations = 1;
        hal->observe(hal->ctx, &stats->observed);
        stats->observed.axi_transactions -= begin.observed.axi_transactions;
        stats->observed.dma_busy_ticks -= begin.observed.dma_busy_ticks;
        stats->observed.dma_compute_overlap_ticks -= begin.observed.dma_compute_overlap_ticks;
        stats->observed.triple_overlap_ticks -= begin.observed.triple_overlap_ticks;
        stats->observed.gpu_clock_busy_ticks -= begin.observed.gpu_clock_busy_ticks;
        stats->observed.dma_gpu_overlap_ticks -= begin.observed.dma_gpu_overlap_ticks;
        stats->observed.dma_tensor_overlap_ticks -= begin.observed.dma_tensor_overlap_ticks;
    }
    FILE *report = trace ? trace : getenv("YSYX_CMDQ_STATS") ? stderr : NULL;
    if (!queue && report)
        fprintf(report, "MMIO arm_actions=%" PRIu64 " arm_reads=%" PRIu64 " arm_writes=%" PRIu64 "\n",
                run.arm_actions, run.arm_reads, run.arm_writes);
    return 0;
}

enum { KV_CMDQ_MIN_WORDS_PER_START = 128 };

static int kv_segment_sparse(const ysyx_program_t *p, uint32_t first, uint32_t end)
{
    const uint8_t *image = NULL;
    size_t bytes = 0;
    uint64_t words = 0, batches = 0;
    for (uint32_t i = first; i < end; ++i) {
        const uint8_t *command = record(p, COMMANDS, i);
        if (get(command, 0) == DMA) {
            words += 9; /* Six writes, idle poll and the final two fence polls. */
        } else if (get(command, 0) == LAUNCH) {
            const uint8_t *stage = record(p, STAGES, get(command, 1));
            const uint32_t count = get(stage, 4);
            if (get(stage, 2) != GPU) {
                words += count / 2u + 3u;
                continue;
            }
            const uint8_t *next = p->sections[DATA].bytes + get(stage, 3);
            const size_t next_bytes = (size_t)count * 4u;
            if (next_bytes != bytes || (image != next && memcmp(image, next, bytes))) {
                ++batches;
                image = next;
                bytes = next_bytes;
            }
            const uint32_t jobs = get(stage, 6);
            words += 3u + (uint64_t)jobs * 6u; /* Includes all page-change fences. */
        }
    }
    if (!batches)
        batches = 1;
    /* Charge fences to launches. Different GPU images guarantee at least
       these batches. Extra CMDQ splits can only lower the mean density. */
    return words < batches * (KV_CMDQ_MIN_WORDS_PER_START - 2u);
}

static int execute_auto(const ysyx_program_t *p, const ysyx_hal_t *hal, uint32_t start,
                        uint32_t end, ysyx_stats_t *stats, FILE *trace, int sparse_known,
                        const char **error)
{
    const int auto_kv = kv_auto(p);
    const int sparse_mmio = auto_kv && (sparse_known || kv_segment_sparse(p, start, end));
    const int mode = sparse_mmio ? 0 : z15_cmdq_select(hal);
    if (mode < 0)
        return fail(error, "Z15 firmware does not advertise Phase 18 CMDQ");
    z15_cmdq_plan *plan = NULL;
    ysyx_stats_t queued = {0};
    if (sparse_mmio) {
        if (trace || getenv("YSYX_CMDQ_STATS"))
            fputs("CMDQ auto: sparse KV segment uses MMIO (probe and recording skipped)\n", trace ? trace : stderr);
    } else if (mode && record_range(p, &plan, &queued, start, end, error)) {
        return -1;
    }
    if (plan && auto_kv &&
        z15_cmdq_count(plan) < z15_cmdq_batches(plan) * KV_CMDQ_MIN_WORDS_PER_START) {
        if (trace || getenv("YSYX_CMDQ_STATS"))
            fprintf(trace ? trace : stderr, "CMDQ auto: KV segment uses MMIO (words=%u starts=%zu)\n",
                    z15_cmdq_count(plan), z15_cmdq_batches(plan));
        z15_cmdq_destroy(plan);
        plan = NULL;
    }
    const int rc = execute_range(p, hal, start, end, stats, trace, error, 0, plan, &queued);
    z15_cmdq_destroy(plan);
    return rc;
}

int ysyx_execute(const ysyx_program_t *p, const ysyx_hal_t *hal, const ysyx_input_t *inputs, size_t count,
                 ysyx_stats_t *stats, FILE *trace, const char **error)
{
    if (!stats)
        return fail(error, "missing runtime statistics");
    const int sparse_mmio = kv_auto(p) && kv_segment_sparse(p, 0, p->sections[COMMANDS].count);
    if (attach(p, hal, inputs, count, sparse_mmio, error))
        return -1;
    return execute_auto(p, hal, 0, p->sections[COMMANDS].count, stats, trace, sparse_mmio, error);
}

static int read_symbol(const ysyx_hal_t *hal, const ysyx_symbol_t *symbol, void *data, size_t size)
{
    if (hal->cache_sync(hal->ctx, symbol->ddr_offset, size, YSYX_SYNC_FOR_HOST) ||
        hal->ddr_read(hal->ctx, symbol->ddr_offset, data, size))
        return -1;
    return 0;
}

int ysyx_read_output(const ysyx_program_t *p, const ysyx_hal_t *hal, const char *name, void *data, size_t size)
{
    ysyx_symbol_t symbol;
    if (ysyx_find_symbol(p, name, YSYX_OUTPUT, &symbol) || size != symbol.bytes)
        return -1;
    return read_symbol(hal, &symbol, data, size) != 0;
}

struct ysyx_c10_session {
    const ysyx_program_t *program;
    const ysyx_hal_t *hal;
    int static_uploaded, frame_ready, failed, selected;
    z15_cmdq_plan *queue;
    ysyx_stats_t queued;

};

typedef struct {
    uint32_t start, end;
} ddr_extent_t;

static void add_ddr_extent(ddr_extent_t *extents, size_t *count, uint32_t start, uint32_t end)
{
    size_t first = 0;
    while (first < *count && extents[first].end < start)
        ++first;
    size_t next = first;
    while (next < *count && extents[next].start <= end) {
        if (extents[next].start < start)
            start = extents[next].start;
        if (extents[next].end > end)
            end = extents[next].end;
        ++next;
    }
    memmove(extents + first + 1u, extents + next, (*count - next) * sizeof(*extents));
    extents[first] = (ddr_extent_t){start, end};
    *count = *count - (next - first) + 1u;
}

static int covers_ddr_extent(const ddr_extent_t *extents, size_t count, uint32_t start, uint32_t end)
{
    for (size_t i = 0; i < count && extents[i].start <= start; ++i)
        if (end <= extents[i].end)
            return 1;
    return 0;
}

static int intersects_initial(const ysyx_program_t *p, uint32_t start, uint32_t end)
{
    for (uint32_t i = 0; i < p->sections[INITIAL].count; ++i) {
        const uint8_t *initial = record(p, INITIAL, i);
        if (get(initial, 0) >= end)
            break;
        if (start < get(initial, 0) + get(initial, 1))
            return 1;
    }
    return 0;
}

static const char *resident_layout(const ysyx_program_t *p, ddr_extent_t *extents)
{
    size_t count = 0;
    for (uint32_t i = 0; i < p->sections[INITIAL].count; ++i) {
        const uint8_t *initial = record(p, INITIAL, i);
        add_ddr_extent(extents, &count, get(initial, 0), get(initial, 0) + get(initial, 1));
    }
    for (size_t i = 0; i < ysyx_program_symbol_count(p); ++i) {
        ysyx_symbol_t symbol;
        if (ysyx_program_symbol(p, i, &symbol) || !(symbol.flags & YSYX_INPUT))
            continue;
        const uint32_t start = symbol.ddr_offset, end = start + symbol.bytes;
        if (intersects_initial(p, start, end))
            return "resident input aliases the static DDR image";
        for (size_t j = 0; j < i; ++j) {
            ysyx_symbol_t other;
            if (!ysyx_program_symbol(p, j, &other) && (other.flags & YSYX_INPUT) &&
                spans_intersect(start, symbol.bytes, other.ddr_offset, other.bytes))
                return "resident inputs overlap in DDR";
        }
        /* Optional inputs may not provide the only initialization of a read. */
        if (symbol.flags & YSYX_REQUIRED)
            add_ddr_extent(extents, &count, start, end);
    }
    for (uint32_t i = 0; i < p->sections[COMMANDS].count; ++i) {
        const uint8_t *command = record(p, COMMANDS, i);
        if (get(command, 0) != DMA)
            continue;
        const uint8_t *move = record(p, MOVES, get(command, 1));
        const uint32_t start = get(move, 1), end = start + get(move, 3);
        if (get(move, 0) == DMA_STORE) {
            if (intersects_initial(p, start, end))
                return "resident DMA store aliases the static DDR image";
            /* launch_dma serializes DDR transfers even across SRAM halves. */
            add_ddr_extent(extents, &count, start, end);
        } else if (!covers_ddr_extent(extents, count, start, end)) {
            return "resident DMA load lacks a current-frame DDR source";
        }
    }
    for (size_t i = 0; i < ysyx_program_symbol_count(p); ++i) {
        ysyx_symbol_t symbol;
        if (!ysyx_program_symbol(p, i, &symbol) && (symbol.flags & YSYX_OUTPUT) &&
            !covers_ddr_extent(extents, count, symbol.ddr_offset, symbol.ddr_offset + symbol.bytes))
            return "resident output lacks a current-frame DDR source";
    }
    return NULL;
}

int ysyx_c10_session_open(const ysyx_program_t *p, const ysyx_hal_t *hal,
                         ysyx_c10_session_t **out, const char **error)
{
    if (!out)
        return fail(error, "missing resident session handle");
    *out = NULL;
    if (compatible_hal(p, hal, error))
        return -1;
    if (p->kv_steps)
        return fail(error, "KV bundles require the stepwise KV session");
    const size_t extent_count = (size_t)p->sections[INITIAL].count + p->sections[SYMBOLS].count +
                                p->sections[MOVES].count + 1u;
    ddr_extent_t *extents = calloc(extent_count, sizeof(*extents));
    if (!extents)
        return fail(error, "out of memory checking resident DDR extents");
    const char *reason = resident_layout(p, extents);
    free(extents);
    if (reason)
        return fail(error, reason);
    *out = calloc(1, sizeof(**out));
    if (!*out)
        return fail(error, "out of memory opening a resident session");
    (*out)->program = p;
    (*out)->hal = hal;
    return 0;
}

static double monotonic_ms(void)
{
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now))
        return 0.0;
    return (double)now.tv_sec * 1e3 + (double)now.tv_nsec * 1e-6;
}

int ysyx_c10_session_run(ysyx_c10_session_t *s, const ysyx_input_t *inputs, size_t count,
                        ysyx_stats_t *stats, ysyx_c10_timing_t *timing,
                        FILE *trace, const char **error)
{
    ysyx_stats_t frame = {0};
    ysyx_c10_timing_t stage = {0};
    if (stats)
        *stats = frame;
    if (timing)
        *timing = stage;
    if (!s)
        return fail(error, "missing resident session");
    s->frame_ready = 0;
    if (s->failed)
        return fail(error, "resident session has a prior I/O or ABI fault");
    const double begin = monotonic_ms();
    if (!inputs && count)
        return fail(error, "missing runtime inputs");
    if (validate_inputs(s->program, inputs, count, error))
        return -1;

    const ysyx_program_t *p = s->program;
    const ysyx_hal_t *hal = s->hal;
    run_t run = {.program = p, .hal = hal, .cooperative_poll = !hal->observe};
    const char *failure = NULL;
    if (ready_and_idle(&run)) {
        failure = "Z15 ABI absent, busy or reporting a fault before resident frame";
    } else {
        if (!s->selected) {
            const int mode = z15_cmdq_select(hal);
            if (mode < 0)
                return fail(error, "Z15 firmware does not advertise Phase 18 CMDQ");
            if (mode && record_range(p, &s->queue, &s->queued, 0, p->sections[COMMANDS].count, error)) {
                s->failed = 1;
                return -1;
            }
            s->selected = 1;
        }
        if (s->queue && !z15_cmdq_idle(hal))
            return fail(error, "Z15 CMDQ is busy or reports a pending fault");
        const double copy_begin = monotonic_ms();
        const int write_failed = (!s->static_uploaded && write_static(p, hal, &stage.static_h2d_bytes)) ||
                                 write_inputs(p, hal, inputs, count, &stage.dynamic_h2d_bytes);
        const double execute_begin = monotonic_ms();
        stage.t_h2d_ms = execute_begin - copy_begin;
        if (write_failed) {
            failure = "resident DDR transfer failed";
        } else {
            s->static_uploaded = 1;
            if (execute_range(p, hal, 0, p->sections[COMMANDS].count, &frame, trace,
                              &failure, 1, s->queue, &s->queued) == 0 && ready_and_idle(&run))
                failure = "Z15 ABI absent, busy or reporting a fault after resident frame";
            stage.t_execute_ms = monotonic_ms() - execute_begin;
        }
    }
    if (failure) {
        uint32_t abi_error;
        if (!read32(&run, Z15_ERROR, &abi_error)) {
            frame.abi_error = abi_error;
            frame.invalid_dma_descriptors = !!(abi_error & Z15_ERR_DMA_DESC);
        }
        s->failed = 1;
    } else {
        s->frame_ready = 1;
        stage.hardware_counters_valid = 1;
    }
    stage.t_e2e_ms = monotonic_ms() - begin;
    stage.stats = frame;
    if (stats)
        *stats = frame;
    if (timing)
        *timing = stage;
    return failure ? fail(error, failure) : 0;
}

int ysyx_c10_session_read(ysyx_c10_session_t *s, const char *name, void *data, size_t size)
{
    if (!s || !s->frame_ready || !name || !data)
        return -1;
    ysyx_symbol_t symbol;
    if (ysyx_find_symbol(s->program, name, YSYX_OUTPUT, &symbol) || size != symbol.bytes)
        return -1;
    if (read_symbol(s->hal, &symbol, data, size)) {
        s->frame_ready = 0;
        s->failed = 1;
        return -1;
    }
    return 0;
}

int ysyx_c10_session_static_output(const ysyx_c10_session_t *s, const char *name)
{
    ysyx_symbol_t symbol;
    if (!s || !name || ysyx_find_symbol(s->program, name, YSYX_OUTPUT, &symbol))
        return 0;
    const ysyx_program_t *p = s->program;
    uint32_t covered = symbol.ddr_offset;
    const uint32_t end = covered + symbol.bytes;
    for (uint32_t i = 0; i < p->sections[INITIAL].count && covered < end; ++i) {
        const uint8_t *initial = record(p, INITIAL, i);
        const uint32_t at = get(initial, 0), next = at + get(initial, 1);
        if (at > covered)
            break;
        if (covered < next)
            covered = next;
    }
    return covered >= end;
}

void ysyx_c10_session_close(ysyx_c10_session_t *s)
{
    if (s)
        z15_cmdq_destroy(s->queue);
    free(s);
}

struct ysyx_kv_session {
    const ysyx_program_t *program;
    const ysyx_hal_t *hal;
    uint32_t cursor, next_step;
    int failed;
    int sparse_mmio;
};

uint32_t ysyx_kv_step_count(const ysyx_program_t *p)
{
    return p ? p->kv_steps : 0;
}

int ysyx_kv_begin(const ysyx_program_t *p, const ysyx_hal_t *hal, const ysyx_input_t *inputs,
                  size_t count, ysyx_kv_session_t **out, const char **error)
{
    if (!out)
        return fail(error, "missing KV session handle");
    *out = NULL;
    if (!ysyx_kv_step_count(p))
        return fail(error, "program has no KV checkpoints");
    ysyx_kv_session_t *session = calloc(1, sizeof(*session));
    if (!session)
        return fail(error, "out of memory opening KV session");
    session->sparse_mmio = kv_auto(p) && kv_all_sparse(p);
    if (attach(p, hal, inputs, count, session->sparse_mmio, error)) {
        free(session);
        return -1;
    }
    session->program = p;
    session->hal = hal;
    *out = session;
    return 0;
}

static int kv_appendable(const ysyx_kv_session_t *session)
{
    return session && !session->failed && session->next_step < session->program->kv_steps;
}

int ysyx_kv_step(ysyx_kv_session_t *s, uint32_t step, ysyx_stats_t *stats, FILE *trace,
                 const char **error)
{
    if (!stats || !kv_appendable(s) || s->next_step != step)
        return fail(error, "unexpected KV step or closed/failed KV session");
    const ysyx_program_t *p = s->program;
    uint32_t end = s->cursor;
    while (end < p->sections[COMMANDS].count && get(record(p, COMMANDS, end), 0) != KV_YIELD)
        ++end;
    if (end == p->sections[COMMANDS].count || execute_auto(p, s->hal, s->cursor, end, stats, trace, s->sparse_mmio, error)) {
        s->failed = 1;
        return end == p->sections[COMMANDS].count ? fail(error, "missing KV checkpoint") : -1;
    }
    s->cursor = end + 1u;
    ++s->next_step;
    return 0;
}

int ysyx_kv_write_input(ysyx_kv_session_t *s, const ysyx_input_t *input, const char **error)
{
    ysyx_symbol_t symbol;
    if (!kv_appendable(s) || !input || !input->name || !input->data ||
        ysyx_find_symbol(s->program, input->name, YSYX_INPUT, &symbol) || symbol.bytes != input->size)
        return fail(error, "unknown KV input or invalid input size/session");
    if (s->hal->ddr_write(s->hal->ctx, symbol.ddr_offset, input->data, input->size) ||
        s->hal->cache_sync(s->hal->ctx, symbol.ddr_offset, input->size, YSYX_SYNC_FOR_DEVICE)) {
        s->failed = 1;
        return fail(error, "KV runtime input write failed");
    }
    return 0;
}

int ysyx_kv_read_output(const ysyx_kv_session_t *s, const char *name, void *data, size_t size)
{
    ysyx_symbol_t symbol;
    if (!s || s->failed || !s->next_step || !name || !data ||
        ysyx_find_symbol(s->program, name, YSYX_OUTPUT, &symbol) || size != symbol.bytes)
        return -1;

    /* Commands before the cursor have drained. A tensor can span several stores. */
    uint64_t covered = symbol.ddr_offset;
    uint64_t end = covered + symbol.bytes;
    while (covered < end) {
        uint64_t next = covered;
        for (uint32_t i = 0; i < s->cursor; ++i) {
            const uint8_t *command = record(s->program, COMMANDS, i);
            if (get(command, 0) != DMA)
                continue;
            const uint8_t *move = record(s->program, MOVES, get(command, 1));
            uint64_t start = get(move, 1);
            uint64_t finish = start + get(move, 3);
            if (get(move, 0) == DMA_STORE && start <= covered && finish > next)
                next = finish;
        }
        if (next == covered)
            return -1;
        covered = next;
    }
    return s->hal->cache_sync(s->hal->ctx, symbol.ddr_offset, size, YSYX_SYNC_FOR_HOST) ||
           s->hal->ddr_read(s->hal->ctx, symbol.ddr_offset, data, size);
}

int ysyx_kv_feedback(ysyx_kv_session_t *s, const char *output, const char *input, const char **error)
{
    ysyx_symbol_t src, dst;
    if (!kv_appendable(s) || !s->next_step || !output || !input ||
        ysyx_find_symbol(s->program, output, YSYX_OUTPUT, &src) ||
        ysyx_find_symbol(s->program, input, YSYX_INPUT, &dst) ||
        src.bytes != dst.bytes || src.dtype != dst.dtype)
        return fail(error, "KV feedback requires matching output and input dtype and size");
    uint8_t *data = malloc(src.bytes);
    if (!data)
        return fail(error, "out of memory copying KV feedback");
    int rc;
    if (ysyx_kv_read_output(s, output, data, src.bytes))
        rc = fail(error, "KV feedback read failed");
    else {
        const ysyx_input_t binding = {input, data, src.bytes};
        rc = ysyx_kv_write_input(s, &binding, error);
    }
    free(data);
    return rc;
}

void ysyx_kv_close(ysyx_kv_session_t *s)
{
    free(s);
}
