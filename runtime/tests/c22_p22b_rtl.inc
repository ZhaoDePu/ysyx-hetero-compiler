void hp3(Runtime& rt, unsigned ddr, unsigned sram, unsigned bytes, bool store, unsigned tag)
{
    const z15_p22_rect rect[3] = {{}, {}, {Z15_POOL_BASE + ddr, sram, bytes, 1, bytes, bytes, tag, store}};
    require(!z15_p22_tri(rt.plan.get(), rt.caps, 4, rect), "compile HP3 descriptor");
}

void tri()
{
    Runtime rt(true);
    constexpr unsigned bytes = 32768;
    const unsigned local[] = {0, 0x100000, 0x20020};
    z15_p22_rect fetch[3], store[3];
    std::vector<uint8_t> expected(bytes * 3), observed(expected.size());
    for (unsigned lane = 0; lane < 3; ++lane) {
        for (unsigned k = 0; k < bytes; ++k)
            expected[lane * bytes + k] = (k ^ (lane * 55)) & 255;
        fetch[lane] = {Z15_POOL_BASE + data_ddr + lane * bytes, local[lane], bytes, 1, bytes, bytes, lane, 0};
        store[lane] = {Z15_POOL_BASE + final_ddr + lane * bytes, local[lane], bytes, 1, bytes, bytes, lane + 4, 1};
    }
    Rig::put(&rt.rig, data_ddr, expected.data(), expected.size());
    require(!z15_p22_tri(rt.plan.get(), rt.caps, 7, fetch) &&
            !z15_p22_tri(rt.plan.get(), rt.caps, 7, store), "emit concurrent physical ports");
    const auto s = rt.run(0x600000, 0x710000, 1);
    Rig::get(&rt.rig, final_ddr, observed.data(), observed.size());
    equal(observed, expected, "all three DMA lanes");
    for (unsigned lane = 0; lane < 3; ++lane) {
        const unsigned base = 0x300 + lane * 64;
        require(rt.rig.read(base + 0x20) == lane + 4 && counter(rt.rig, base + 0x24) == bytes &&
                counter(rt.rig, base + 0x2c) == bytes, "TRI completion tag and bytes");
    }
    require(rt.rig.hp3_read_bytes >= bytes && rt.rig.hp3_write_bytes >= bytes, "real HP3 AXI traffic");
    printf("C22B_TRI PASS lanes=3 bytes_each=%u cycles=%llu all_busy=%llu all_transfer=%llu\n",
           bytes, (unsigned long long)s.cycles, (unsigned long long)counter(rt.rig, 0x3c4),
           (unsigned long long)counter(rt.rig, 0x3cc));
}

void gqa(const std::vector<uint8_t>& fixture, const std::vector<uint8_t>& gold, bool resident)
{
    Runtime rt(true);
    constexpr unsigned qr = 0x10000, stage = 0x20000, result = 0x50000, a8 = 0x52000, scale = 0x53000;
    constexpr unsigned kv_ddr = 0x100000;
    const unsigned n = word(fixture.data() + 8);
    require(word(fixture.data() + 4) == 6 && n && n <= 2048 &&
            fixture.size() == 3600 + 272*n && gold.size() == 4536, "GQA fixture geometry");
    Rig::put(&rt.rig, data_ddr, fixture.data()+16, 3584);
    Rig::put(&rt.rig, kv_ddr, fixture.data()+3600, 272*n);
    rt.dma(data_ddr, qr, 3584, 0);
    unsigned tag = 1;
    const unsigned prefix_bytes = (n * 272u + 31u) & ~31u;
    const bool keep = resident && prefix_bytes <= result - stage;
    if (keep)
        hp3(rt, kv_ddr, stage, prefix_bytes, false, tag++);
    for (unsigned head = 0; head < 14; ++head) {
        z15_p22_attention state{};
        require(!z15_p22_gqa_begin(rt.plan.get(), rt.caps, &state, qr + head*256, n, head), "begin GQA");
        for (unsigned pass = 0; pass < 2; ++pass)
            for (unsigned first = 0; first < n; first += 480) {
                const unsigned valid = std::min(480u, n - first);
                const unsigned local = stage + (keep ? first * 272u : 0u);
                if (!keep)
                    hp3(rt, kv_ddr + first*272, local, (valid*272 + 31u)&~31u, false, tag++);
                require(!z15_p22_gqa_tile(rt.plan.get(), rt.caps, &state, local, result + head*256,
                                          first, valid, pass), "emit GQA tile");
            }
        require(!state.valid, "finish exact two passes");
    }
    require(!z15_p22_g64(rt.plan.get(), rt.caps, 896, result, a8, scale), "emit final group quantizer");
    rt.dma(final_ddr, result, 3584, 1);
    rt.dma(final_ddr + 3584, a8, 896, 1);
    rt.dma(final_ddr + 4480, scale, 64, 1);
    const auto s = rt.run(0x600000, 0x710000, 1);
    std::vector<uint8_t> out(4536);
    Rig::get(&rt.rig, final_ddr, out.data(), out.size());
    equal(out, gold, "GQA Q16/A8/scale");
    printf("C22B_GQA PASS n=%u resident=%u bytes=%zu cycles=%llu HP3_read=%llu\n", n, unsigned(keep), out.size(),
           (unsigned long long)s.cycles, (unsigned long long)rt.rig.hp3_read_bytes);
}

void rope_kv(const std::vector<uint8_t>& rope, const std::vector<uint8_t>& rotated,
             const std::vector<uint8_t>& kv, const std::vector<uint8_t>& kvgold, bool odd)
{
    Runtime rt(true);
    constexpr unsigned x = 0x10000, coeff = 0x12000, q = 0x14000, pair = 0x18000;
    require(rope.size() == 4368 && rotated.size() == 4096 && kv.size() == 1040 && kvgold.size() == 272,
            "RoPE/KV fixture geometry");
    std::vector<uint8_t> raw(544, 0xd3), expected = raw;
    constexpr unsigned kv_ddr = 0x100000;
    Rig::put(&rt.rig, data_ddr, rope.data()+272, 4096);
    Rig::put(&rt.rig, data_ddr+4096, kv.data()+528, 512);
    Rig::put(&rt.rig, data_ddr+4608, rope.data()+16, 256);
    Rig::put(&rt.rig, kv_ddr, raw.data(), raw.size());
    rt.dma(data_ddr, x, 4608, 0);
    rt.dma(data_ddr+4608, coeff, 256, 0);
    hp3(rt, kv_ddr, pair, 544, false, 1);
    require(!z15_p22_rope_kv(rt.plan.get(), rt.caps, x, coeff, q, pair + (odd ? 272u : 0u)),
            "emit RoPE/KV");
    hp3(rt, kv_ddr, pair, 544, true, 2);
    rt.dma(final_ddr, q, 3584, 1);
    const auto s = rt.run(0x600000, 0x710000, 1);
    std::copy(kvgold.begin(), kvgold.end(), expected.begin() + (odd ? 272 : 0));
    Rig::get(&rt.rig, kv_ddr, raw.data(), raw.size());
    equal(raw, expected, "compact KV and preserved neighbor");
    raw.resize(3584);
    Rig::get(&rt.rig, final_ddr, raw.data(), raw.size());
    equal(raw, {rotated.begin(), rotated.begin()+3584}, "Q16 RoPE");
    printf("C22B_ROPE PASS odd=%u Q=%zu pair=%zu cycles=%llu\n", unsigned(odd), raw.size(), expected.size(),
           (unsigned long long)s.cycles);
}
