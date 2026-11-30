#include "layout.h"
#include "sim_g11.hpp"
#include "attn_model.h"

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>

using namespace g11test;

struct Fixture {
    std::vector<uint8_t> bytes;
    size_t at = 0;

    explicit Fixture(const std::string &path) {
        std::ifstream f(path, std::ios::binary);
        require(bool(f), "missing fixture " + path);
        bytes.assign(std::istreambuf_iterator<char>(f), {});
    }

    const uint8_t *read(unsigned count) {
        require(bytes.size() - at >= count, "truncated fixture");
        const auto *p = bytes.data() + at;
        at += count;
        return p;
    }
};

static uint32_t word(const uint8_t *b)
{
    return uint32_t(b[0]) | uint32_t(b[1]) << 8 | uint32_t(b[2]) << 16 | uint32_t(b[3]) << 24;
}

static void load(Simulation &sim, unsigned address, const uint8_t *src, unsigned length)
{
    require(!(length & 3), "unaligned fixture length");
    for (unsigned i = 0; i < length; i += 4)
        sim.put(address + i, word(src + i));
}

static unsigned mismatch(Simulation &sim, unsigned address, const uint8_t *ref, unsigned bytes)
{
    unsigned bad = 0;
    for (unsigned i = 0; i < bytes; i += 4) {
        const auto xor_word = sim.get(address + i) ^ word(ref + i);
        for (unsigned j = 0; j < 32; j += 8)
            bad += ((xor_word >> j) & 255u) != 0;
    }
    return bad;
}

static unsigned phase(Simulation &sim, unsigned op, unsigned count, unsigned first = 0,
                      unsigned step = 1, unsigned threads = 8)
{
    std::vector<Job> jobs;
    for (unsigned w = 0; w < count; ++w)
        jobs.push_back({threads, {op, first + step * w, w, 0}});
    const auto measured = sim.run(jobs, 160000000);
    if (std::getenv("C22_PROFILE"))
        std::cerr << "phase," << op << ',' << count << ',' << first << ',' << measured.cycles
                  << ',' << measured.conflicts << ',' << measured.retired << '\n';
    return measured.cycles;
}

static void compare(Simulation &sim, Fixture &f, const std::string &name, unsigned layer,
                    unsigned seq, unsigned width, unsigned cycles, unsigned kv_bad)
{
    const auto *q16 = f.read(width * 4);
    unsigned exact = 0;
    int64_t abs_max = 0;
    double rel_max = 0;
    for (unsigned i = 0; i < width; ++i) {
        const int32_t got = sim.get(C22_NL_Q16 + 4 * i);
        const int32_t ref = word(q16 + 4 * i);
        const int64_t err = std::abs(int64_t(got) - ref);
        exact += err == 0;
        abs_max = std::max(abs_max, err);
        if (ref)
            rel_max = std::max(rel_max, double(err) / std::abs(int64_t(ref)));
    }
    const auto a8_bad = mismatch(sim, C22_A8, f.read(width), width);
    const auto scale_bad = mismatch(sim, C22_SCALE, f.read(width / 16), width / 16);
    require(f.at == f.bytes.size(), "fixture trailing data");
    if (name == "swi") {
        unsigned different = 0;
        for (unsigned i = 0; i < width; ++i) {
            const int32_t x = word(f.bytes.data() + 4 * i);
            const int32_t up = word(f.bytes.data() + 4 * (width + i));
            different += int32_t(sim.get(C22_NL_Q16 + 4 * i)) != c22_swi_model(x, up);
        }
        std::cerr << "silu_rom_model," << layer << ',' << width - different << ',' << width << '\n';
    }
    std::cout << name << ',' << layer << ',' << seq << ',' << cycles << ',' << exact << ','
              << width << ',' << width - a8_bad << ',' << width << ',' << scale_bad << ','
              << kv_bad << ',' << abs_max << ',' << std::setprecision(10) << rel_max << std::endl;
}

static void audit_attention_model(Simulation &sim, unsigned layer, unsigned seq, const uint8_t *input)
{
    // Check Q/K rotation separately. Then use the RTL cache bytes and Q
    // as inputs to the arithmetic model to isolate the attention stage.
    const double turn = 4294967296.0 / (2.0 * std::acos(-1.0));
    unsigned rope_match = 0;
    for (unsigned d = 0; d < 32; ++d) {
        const uint32_t frequency = uint32_t(std::llround(turn * std::pow(1000000.0, -d / 32.0)));
        const uint32_t angle = (seq - 1) * frequency;
        const int32_t c = c22_q15_model(angle + 0x40000000u), s = c22_q15_model(angle);
        for (unsigned h = 0; h < C22_QKV_HEADS; ++h) {
            const unsigned a = h * 64 + d, b = a + 32;
            const int32_t u = word(input + 4 * a), v = word(input + 4 * b);
            rope_match += int32_t(sim.get(C22_NL_IN + 4 * a)) ==
                c22_round_state(int64_t(c) * u - int64_t(s) * v, 15);
            rope_match += int32_t(sim.get(C22_NL_IN + 4 * b)) ==
                c22_round_state(int64_t(s) * u + int64_t(c) * v, 15);
        }
    }
    unsigned kv_match = 0;
    const unsigned tail = C22_KV + (seq - 1) * C22_KV_BYTES;
    for (unsigned h = 0; h < 4; ++h) {
        const unsigned addr = h < 2 ? C22_NL_IN + (14 + h) * 256 : C22_NL_AUX + (h - 2) * 256;
        int32_t x[64];
        unsigned peak = 0;
        for (unsigned d = 0; d < 64; ++d) {
            x[d] = sim.get(addr + 4 * d);
            peak = std::max(peak, unsigned(std::abs(x[d])));
        }
        const unsigned scale = std::max(1u, (peak + 63u) / 127u);
        kv_match += sim.get(tail + h * 68 + 64) == scale;
        for (unsigned i = 0; i < 64; i += 4) {
            const uint32_t got = sim.get(tail + h * 68 + i);
            for (unsigned d = 0; d < 4; ++d) {
                const int32_t v = x[i + d];
                const int q = std::min(127u, (unsigned(std::abs(v)) + scale / 2) / scale);
                kv_match += int8_t(got >> (8 * d)) == (v < 0 ? -q : q);
            }
        }
    }
    unsigned attention_match = 0;
    for (unsigned group = 0; group < 2; ++group) {
        std::vector<int32_t> keys(seq * 64), values(seq * 64);
        for (unsigned p = 0; p < seq; ++p) {
            const unsigned record = C22_KV + p * C22_KV_BYTES + group * 68;
            const unsigned ks = sim.get(record + 64), vs = sim.get(record + 200);
            for (unsigned i = 0; i < 64; i += 4) {
                const uint32_t k = sim.get(record + i), v = sim.get(record + 136 + i);
                for (unsigned d = 0; d < 4; ++d) {
                    keys[p * 64 + i + d] = int8_t(k >> (8 * d)) * int32_t(ks);
                    values[p * 64 + i + d] = int8_t(v >> (8 * d)) * int32_t(vs);
                }
            }
        }
        for (unsigned head = group * 7; head < (group + 1) * 7; ++head) {
            int32_t q[64], out[64];
            for (unsigned d = 0; d < 64; ++d)
                q[d] = sim.get(C22_NL_IN + (head * 64 + d) * 4);
            c22_head_model(q, keys.data(), values.data(), seq, 64, out);
            for (unsigned d = 0; d < 64; ++d)
                attention_match += int32_t(sim.get(C22_NL_Q16 + (head * 64 + d) * 4)) == out[d];
        }
    }
    std::cerr << "attention_rom_model," << layer << ',' << seq << ',' << rope_match << ",1024,"
              << attention_match << ",896," << kv_match << ",260\n";
}

static void run_nonlinear(const std::vector<Word> &program, const std::string &file,
                          const std::string &name, unsigned layer, unsigned seq)
{
    Simulation sim(program);
    Fixture f(file);
    if (name == "rms" || name == "swi") {
        const unsigned width = name == "rms" ? C22_HIDDEN : C22_INTER;
        load(sim, C22_NL_IN, f.read(width * 4), width * 4);
        load(sim, C22_NL_AUX, f.read(width * 4), width * 4);
        const unsigned cycles = name == "rms" ?
            phase(sim, C22_NORM_STATS, 1) + phase(sim, C22_NORM_MERGE, 1, 0, 1, 1) +
            phase(sim, C22_NORM_A8, 2) :
            phase(sim, C22_SWIGLU_A8, 8);
        if (name == "rms") {
            uint64_t squares = 0;
            for (unsigned i=0;i<width;++i) {
                int64_t v = (int32_t)word(f.bytes.data()+4*i);
                squares += v*v;
            }
            std::cerr << "rms root got=" << sim.get(C22_STATS) << " expected="
                      << std::sqrt(double(squares/width+4295)) << '\n';
        }
        compare(sim, f, name, layer, seq, width, cycles, 0);
        return;
    }

    load(sim, C22_NL_IN, f.read(C22_QKV_HEADS * 64 * 4), C22_QKV_HEADS * 64 * 4);
    load(sim, C22_NL_AUX, f.read(2 * 64 * 4), 2 * 64 * 4);
    const auto *cache = f.read(seq * C22_KV_BYTES);
    load(sim, C22_KV, cache, (seq - 1) * C22_KV_BYTES);
    for (unsigned i = 0; i < 14 * 32; ++i)
        sim.put(C22_ATTN_EXCHANGE + i * 4, 0);
    sim.put(C22_ARGS, seq - 1);
    sim.put(C22_ARGS + 4, seq);
    const double turn = 4294967296.0 / (2.0 * std::acos(-1.0));
    for (unsigned d = 0; d < 32; ++d)
        sim.put(C22_PHASE + 4 * d, uint32_t(std::llround(turn * std::pow(1000000.0, -d / 32.0))));
    unsigned cycles = phase(sim, C22_ROPE, 8, 0, 2);
    cycles += phase(sim, C22_APPEND, 1);
    cycles += phase(sim, C22_ATTN, 8) + phase(sim, C22_ATTN, 6, 8);
    const unsigned bytes = C22_KV_BYTES;
    const unsigned kv_bad = mismatch(sim, C22_KV + (seq - 1) * bytes, cache + (seq - 1) * bytes, bytes);
    if (std::getenv("C22_PROFILE"))
        audit_attention_model(sim, layer, seq, f.bytes.data());
    compare(sim, f, name, layer, seq, C22_HIDDEN, cycles, kv_bad);
}

static void run_top(const std::vector<Word> &program, const std::string &file, bool adversarial)
{
    Fixture f(file);
    constexpr unsigned vocab = 151936;
    auto *src = f.bytes.data();
    require(f.bytes.size() == vocab * 4, "unexpected LM head fixture size");
    if (adversarial) {
        /* Force both a masked winner and a tie across the second tile boundary. */
        std::fill(f.bytes.begin(), f.bytes.end(), 0u);
        src[103999 * 4] = 250;
        src[104000 * 4] = 250;
        src[151643 * 4] = 252;
        src[151645 * 4] = 252;
    }
    Simulation sim(program);
    unsigned cycles = 0;
    for (unsigned at = 0; at < vocab; at += C22_TOP_WORDS) {
        const unsigned count = std::min(unsigned(C22_TOP_WORDS), vocab - at);
        load(sim, C22_TOP_INPUT, src + at * 4, count * 4);
        sim.put(C22_ARGS, at);
        sim.put(C22_ARGS + 4, count);
        cycles += phase(sim, C22_TOP_SCAN, 8) + phase(sim, C22_TOP_MERGE, 1, 0, 1, 1);
    }
    int32_t best[2] = {std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::min()};
    unsigned ids[2] = {vocab, vocab};
    for (unsigned i = 0; i < vocab; ++i) {
        const int32_t score = word(src + i * 4);
        for (unsigned k = 0; k < 2; ++k) {
            if (k && (i == 151643 || i == 151645))
                continue;
            if (ids[k] == vocab || score > best[k]) {
                ids[k] = i;
                best[k] = score;
            }
        }
    }
    for (unsigned k = 0; k < 2; ++k) {
        const auto got_score = int32_t(sim.get(C22_TOP_RESULT + 8 * k));
        const auto got_id = sim.get(C22_TOP_RESULT + 8 * k + 4);
        require(got_score == best[k] && got_id == ids[k],
                "Top1 mismatch: got " + std::to_string(got_id) + " score " + std::to_string(got_score) +
                ", expected " + std::to_string(ids[k]) + " score " + std::to_string(best[k]));
    }
    std::cout << "top," << (adversarial ? "adversarial" : "real") << ',' << cycles << ','
              << ids[0] << ',' << best[0] << ',' << ids[1] << ',' << best[1] << std::endl;
}

int main(int argc, char **argv)
{
    try {
        require(argc == 6 || argc == 4, "usage: replay BIN FIXTURE (rms|swi|attn LAYER SEQ | top|tie)");
        const auto program = read_program(argv[1]);
        require(entry + 4 * program.size() < 0x4000 && stub_base + warps * stub_stride <= entry,
                "program/stub out of the ABI window");
        const std::string name = argv[3];
        if (argc == 4) {
            require(name == "top" || name == "tie", "invalid Top1 fixture");
            run_top(program, argv[2], name == "tie");
        } else {
            require(name == "rms" || name == "swi" || name == "attn", "invalid kernel");
            const auto layer = std::stoul(argv[4]), seq = std::stoul(argv[5]);
            require(layer < 24 && seq > 0 && seq <= 512, "layer or sequence length out of range");
            run_nonlinear(program, argv[2], name, layer, seq);
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
