"""Phase 23 SRAM and high-pool planning plus the Decode sensitivity model."""

import argparse
import csv
from dataclasses import asdict, dataclass
import json
from math import ceil
from pathlib import Path

from tools.c23_qwen15b import CTX, G, H, I, LAYERS, PROJECTS, V

MIB = 1 << 20
HALF = MIB
POOL_BASE = 0x8_0000_0000
POOL = 1536 * MIB
KV_STRIDE = 528
MAX_SEGMENT = 262144
CLOCK = 200_000_000
V13_PREFILL = dict(wall=29483394, tc=17016132, vc=9305696, mover=16332961,
                   axi=512431072, bits="0.5B S3-H2")


@dataclass(frozen=True)
class Span:
    name: str
    start: int
    length: int

    @property
    def end(self):
        return self.start + self.length


def validate(spans, des):
    last = 0
    for x in sorted(spans, key=lambda s: s.start):
        if x.length <= 0 or x.start < last or x.end > des or x.start % 32 or x.length % 32:
            raise ValueError(f"invalid interval {x} with previous end {last}")
        last = x.end


def layout():
    projection = [
        Span("A8 and split UQ16 scales", 0x00000, 0x04000),
        Span("INT32 partials", 0x04000, 0x14000),
        Span("W24 scales", 0x18000, 0x14000),
        Span("Q16 result and bias", 0x2c000, 0x04000),
        Span("weight tile", 0x30000, 0x8c000),
    ]
    live = [
        Span("hidden", 0xc0000, 0x02000),
        Span("delta", 0xc2000, 0x02000),
        Span("gamma", 0xc4000, 0x02000),
        Span("QKV and rotated Q", 0xc6000, 0x04800),
        Span("RoPE coefficients and KV pair", 0xca800, 0x00800),
        Span("context and attention state", 0xcb000, 0x05000),
        Span("gate", 0xd0000, 0x09000),
        Span("up", 0xd9000, 0x09000),
    ]
    stream = [Span("480 KV8 records", 0x30000, 480 * KV_STRIDE)]
    for active in (projection, stream, projection + live, stream + live):
        validate(active, HALF)
    return {"projection": projection, "common_half0": live, "attention_reuses_weight": stream}


def tile_plan(bits):
    entries = []
    for name, n, k, bias in (*PROJECTS, ("embedding/lm_head", V, H, False)):
        wbits = bits if n == V else 4
        cols = 128 if k == I else 256
        groups = k // G
        windows = (128, groups - 128) if groups > 128 else (groups,)
        row = dict(name=name, n=n, k=k, wbits=wbits, cols=cols, tiles=ceil(n / cols),
                   groups=groups, windows="+".join(map(str, windows)),
                   wbytes=groups * cols * G * wbits // 8, psum_bytes=4 * groups * cols,
                   scales_bytes=4 * groups * cols, bias_bytes=4 * cols if bias else 0)
        for key, limit in (("wbytes", 0x8c000), ("psum_bytes", 0x14000), ("scales_bytes", 0x14000)):
            if row[key] > limit:
                raise ValueError(f"{name} exceeds {key}")
        entries.append(row)
    return entries


def commands(tiles, fold, ctx):
    jobs = count = 0
    for tile in tiles:
        reps = 1 if tile["n"] == V else LAYERS
        count += reps * tile["tiles"]
        jobs += reps * tile["tiles"] * sum(ceil(int(g) / fold) for g in tile["windows"].split("+"))
    # Calibrated count envelope surrounds observed 0.5B v13 count (331,541).
    # VC/TMA window and per-layer control transactions remain with folding.
    blocks = ceil(ctx / 480)
    lo = 5 * jobs + 12 * count + LAYERS * (200 + 120 * blocks)
    hi = 7 * jobs + 35 * count + LAYERS * (600 + 300 * blocks)
    segments = ceil(hi / (MAX_SEGMENT - 1))
    return dict(fold=fold, context=ctx, group_jobs=jobs, tiles=count, command_low=lo,
                command_high=hi, segments_reserved=segments, bytes_reserved=segments * MAX_SEGMENT * 8)


def ddr_pool(image, command_bytes):
    parts = []

    def reserve(name, size, align=4096):
        prior_end = parts[-1].end if parts else 0
        start = ceil(prior_end / align) * align
        parts.append(Span(name, start, ceil(size / 32) * 32))

    reserve("weights scales constants", image)
    reserve("KV8 layer-major", LAYERS * CTX * KV_STRIDE)
    reserve("resident linked CMDQ", command_bytes, 2 * MIB)
    reserve("workspace and protocol headroom", 64 * MIB, 2 * MIB)
    parts.append(Span("guard", POOL - 2 * MIB, 2 * MIB))
    validate(parts, POOL)
    return {"base_pa": hex(POOL_BASE), "end_pa_exclusive": hex(POOL_BASE + POOL),
            "pool_bytes": POOL, "regions": [asdict(x) for x in parts],
            "free_before_guard": parts[-1].start - parts[-2].end}


def evaluate_time(weights, ctx, ports, fold):
    # C22B: dual-plane adds two FFN physical passes on 22 layers.
    mac15 = LAYERS * sum(n * k for _, n, k, _ in PROJECTS) + V * H
    mac05 = 24 * (2 * 896**2 + 2 * 896 * 128 + 3 * 896 * 4864) + V * 896 + 22 * 2 * 896 * 4864
    ratio = mac15 / mac05
    dma = weights + 2 * ctx * LAYERS * KV_STRIDE + 3 * MIB
    peak_rate = ports * 16 * CLOCK
    memory_ideal = dma / peak_rate
    tc_ms = V13_PREFILL["tc"] / CLOCK * 1000 * ratio / fold
    # The VC data path remains at v13 rate. The context term uses the observed
    # slope from pos=0 to pos=2047 (42,340,785 vs 9,305,696 VC clocks).
    vc_ms = V13_PREFILL["vc"] / CLOCK * 1000 * ratio
    vc_ms += (42340785 - 9305696) / CLOCK * 1000 * (ctx - 1) / 2047 * (LAYERS * H) / (24 * 896)
    compute = (tc_ms + vc_ms) / 1000
    theoretical = 1 / max(memory_ideal, compute)

    def latency(efficiency, exposed_fraction, fixed):
        mover = memory_ideal / efficiency
        return max(mover, compute) + exposed_fraction * min(mover, compute) + fixed
    fast = latency(0.94, 0.15, 0.006)
    slow = latency(0.80, 0.35, 0.015)
    return dict(ports=ports, fold=fold, context=ctx, weights_B=weights, modeled_transfer_B=dma,
                macs=mac15, tc_ms=round(tc_ms, 3), vc_ms=round(vc_ms, 3),
                ideal_mover_ms=round(memory_ideal * 1000, 3), ideal_tok_s=round(theoretical, 3),
                engineering_low_tok_s=round(1 / slow, 3), engineering_high_tok_s=round(1 / fast, 3))


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("full_meta", type=Path)
    parser.add_argument("int8_head_meta", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    maps, speed, cmd, tile_rows = {}, [], [], []
    for variant, path in (("W4-Full", args.full_meta), ("W4-Body-W8-Head", args.int8_head_meta)):
        meta = json.loads(path.read_text())
        tiles = tile_plan(meta["head_bits"])
        tile_rows.extend(dict(variant=variant, **tile) for tile in tiles)
        plans = [commands(tiles, fold, ctx) for fold in (1, 4, 8) for ctx in (128, 2048)]
        maps[variant] = ddr_pool(meta["bytes"], max(row["bytes_reserved"] for row in plans))
        cmd.extend(dict(variant=variant, **row) for row in plans)
        speed.extend(dict(variant=variant, **evaluate_time(meta["parameter_bytes"], ctx, ports, fold))
                     for ctx in (128, 2048) for ports, fold in ((2, 1), (3, 1), (3, 4), (3, 8)))
    maps["SRAM"] = {key: [asdict(x) for x in ranges] for key, ranges in layout().items()}
    (args.out / "p23-memory.json").write_text(json.dumps(maps, indent=2) + "\n")
    for name, rows in (("p23-decode.csv", speed), ("p23-cmdq.csv", cmd), ("p23-tiles.csv", tile_rows)):
        with (args.out / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    cli()
