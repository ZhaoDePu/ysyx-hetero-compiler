"""Generate and independently verify the P22V1 vectors using only Python."""

import argparse
import hashlib
import json
import math
import random
import struct
from pathlib import Path

VOCAB, GROUP, HIDDEN, KV_WIDTH = 151936, 64, 896, 272
BOUND, Q16, Q24 = 1 << 26, 1 << 16, 1 << 24
TOP, RMS, SWI, ROPE, KV, GQA = range(1, 7)
HEADER = struct.Struct("<4sIII")
NAMES = {TOP: "top", RMS: "rms", SWI: "swiglu", ROPE: "rope", KV: "kv8", GQA: "gqa"}


def words(b, signed=True):
    return [x[0] for x in struct.iter_unpack("<i" if signed else "<I", b)]


def pack(values):
    return b"".join(struct.pack("<i", x) for x in values)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rounded(n, d):
    q, rem = divmod(abs(n), d)
    q += 2 * rem >= d
    return -q if n < 0 else q


def clip(x):
    return min(BOUND, max(-BOUND, x))


def qgroup(row):
    peak = max(map(abs, row))
    scale = max(1, rounded(peak, 127))
    quant = bytes(min(127, max(-127, rounded(x, scale))) & 255 for x in row)
    return quant, scale


def tensor(row):
    blocks = [qgroup(row[i:i + GROUP]) for i in range(0, len(row), GROUP)]
    return pack(row) + b"".join(b for b, _ in blocks) + pack([s for _, s in blocks])


def expneg(rom, x):
    cell, tail = divmod(x, 256)
    if cell >= 4096:
        return 0
    return (rom[cell] * (256 - tail) + rom[cell + 1] * tail + 128) // 256


def rotate(x, coeff):
    out = []
    for off in range(0, len(x), 64):
        a, b = x[off:off + 32], x[off + 32:off + 64]
        pairs = zip(a, b, coeff[::2], coeff[1::2])
        result = [(clip(rounded(u * c - v * s, Q16)), clip(rounded(u * s + v * c, Q16)))
                  for u, v, c, s in pairs]
        out.extend(y for col in zip(*result) for y in col)
    return out


def gqa(q, cache, valid, rom):
    # This independent checker expands K/V to Q16 first and computes each
    # head over the complete prefix. The hardware-oriented C batches 480.
    keys, values = [[], []], [[], []]
    for off in range(0, valid * KV_WIDTH, KV_WIDTH):
        for h, dst in enumerate(keys + values):
            k = off + h * 68
            scale = struct.unpack_from("<I", cache, k + 64)[0]
            codes = struct.unpack_from("<64b", cache, k)
            if not 1 <= scale <= (BOUND + 63) // 127 or -128 in codes:
                raise ValueError("invalid KV8 code or scale")
            dst.append(tuple(code * scale for code in codes))
    result, checkpoints = [], []
    for h in range(14):
        query = q[h * 64:(h + 1) * 64]
        score = [clip(rounded(sum(a * b for a, b in zip(query, v)), 8 * Q16))
                 for v in keys[h // 7]]
        maximum = max(score)
        weights = [expneg(rom, maximum - s) for s in score]
        den = sum(weights)
        mix = [sum(v * w for v, w in zip(col, weights)) for col in zip(*values[h // 7])]
        result.extend(clip(rounded(x, den)) for x in mix)
        peaks, totals = [], []
        through, peak, total = 0, -BOUND, 0
        while through < valid:
            end = min(valid, through + 480)
            peak = max(peak, max(score[through:end]))
            total += sum(weights[through:end])
            peaks.append(peak)
            totals.append(total)
            through = end
        checkpoints.append({"head": h, "pass1_max_after_each_tile": peaks,
                            "pass2_den_after_each_tile": totals, "mix64_final": mix})
    return tensor(result), checkpoints


def evaluate(data, rom):
    if len(data) < HEADER.size:
        raise ValueError("truncated vector")
    tag, op, n, arg = HEADER.unpack_from(data)
    if tag != b"P22V" or op not in NAMES:
        raise ValueError("bad vector magic or op")
    b = data[HEADER.size:]
    if op == TOP and n == VOCAB and arg in (0, 1) and len(b) == n * 4:
        q = words(b)
        all_id = max(range(n), key=lambda i: (q[i], -i))
        masked = max((i for i in range(n) if i not in (151643, 151645)), key=lambda i: (q[i], -i))
        return struct.pack("<IIiIi", (all_id, masked)[arg], all_id, q[all_id], masked, q[masked]), None
    if arg:
        raise ValueError("reserved fixture field")
    if op == RMS and n == HIDDEN and len(b) == n * 8:
        x, g = words(b[:4*n]), words(b[4*n:])
        root = math.isqrt(sum(t * t for t in x) // n + 4295)
        return tensor([clip(rounded(a * gamma, root)) for a, gamma in zip(x, g)]), None
    if op == SWI and 0 < n <= 4864 and n % GROUP == 0 and len(b) == n * 8:
        y = []
        for g, u in zip(words(b[:4*n]), words(b[4*n:])):
            e = expneg(rom, abs(g))
            y.append(clip(rounded(rounded(g * (e if g < 0 else Q24), Q24 + e) * u, Q16)))
        return tensor(y), None
    if op == ROPE and 0 < n <= 16 and len(b) == (n + 1) * 256:
        return pack(rotate(words(b[256:]), words(b[:256]))), None
    if op == KV and n == 4 and len(b) == n * 256:
        payload = []
        for off in range(0, len(b), 256):
            codes, scale = qgroup(words(b[off:off + 256]))
            payload.append(codes + struct.pack("<I", scale))
        return b"".join(payload), None
    if op == GQA and 0 < n <= 2048 and len(b) == HIDDEN * 4 + n * KV_WIDTH:
        return gqa(words(b[:HIDDEN * 4]), b[HIDDEN * 4:], n, rom)
    raise ValueError(f"invalid vector geometry {NAMES[op]}:{n}")


def generate(directory, rom, rope, real):
    rng = random.Random(2201)
    docs = []
    fdir = directory / "vectors"
    fdir.mkdir(parents=True, exist_ok=True)

    def emit(name, op, n, b, arg=0, frozen=None, label="synthetic"):
        data = HEADER.pack(b"P22V", op, n, arg) + b
        gold, check = evaluate(data, rom)
        if frozen is not None and gold != frozen:
            raise ValueError(f"frozen C99 golden differs: {name}")
        stem = fdir / name
        stem.with_suffix(".in.bin").write_bytes(data)
        stem.with_suffix(".out.bin").write_bytes(gold)
        if check is not None:
            stem.with_suffix(".checkpoints.json").write_text(json.dumps(check, indent=2) + "\n")
        docs.append({"case": name, "operation": NAMES[op], "count": n, "source": label,
                     "input_bytes": len(data), "output_bytes": len(gold),
                     "input_sha256": sha(data), "output_sha256": sha(gold)})

    top = [-100] * VOCAB
    for i, score in ((255, -2), (256, -2), (151935, -2), (151643, -1), (151645, -1)):
        top[i] = score
    for mask in (0, 1):
        emit(f"top-ties-mask{mask}", TOP, VOCAB, pack(top), arg=mask)
    emit("top-min", TOP, VOCAB, struct.pack("<i", -2**31) * VOCAB, arg=1)
    emit("rms-zero", RMS, HIDDEN, pack([0] * HIDDEN + [65536] * HIDDEN))
    emit("rms-bounds", RMS, HIDDEN, pack([(-1)**i * (BOUND - i) for i in range(HIDDEN)] +
                                       [(-1)**i * (2**22 - i) for i in range(HIDDEN)]))
    edges = [-BOUND, -1048577, -1048576, -1048575, -257, -256, -255, -1,
             0, 1, 255, 256, 257, 1048575, 1048576, BOUND]
    emit("swiglu-rounding", SWI, 64, pack(edges * 4 + [(-1)**i * (BOUND - 511*i) for i in range(64)]))
    for pos in (0, 480, 2047):
        coeff = rope[pos*256:(pos+1)*256]
        emit(f"rope-pos{pos}", ROPE, 16, coeff + pack([rng.randint(-BOUND, BOUND) for _ in range(1024)]))
    emit("kv8-edges", KV, 4, pack(edges * 16))
    for n in (32, 480, 481, 2048):
        query = [1 << 16] * HIDDEN
        records = []
        for pos in range(n):
            # Forces the final tile to replace the global maximum, and
            # includes nonzero contributions on both sides of the boundary.
            heads = [[-36 if (pos < 480 and n > 480) else 87] * 64,
                     [-(pos % 19) + 23] * 64]
            heads.extend([[rng.randint(-127, 127) for _ in range(64)] for _ in range(2)])
            records.append(b"".join(struct.pack("<64bI", *h, 1024 + (pos % 31)) for h in heads))
        emit(f"gqa-seq{n}", GQA, n, pack(query) + b"".join(records))
    if real:
        for layer in (0, 12, 23):
            for op, width, suffix in ((RMS, HIDDEN, "rms"), (SWI, 4864, "swi")):
                row = (real / f"l{layer:02}-s032-{suffix}.dat").read_bytes()
                emit(f"{NAMES[op]}-real-L{layer}", op, width, row[:width * 8],
                     frozen=row[width * 8:], label="C22-Prep S3-H2/KV8 frozen C99")
        for n in (32, 512):
            data = (real / f"l00-s{n:03}-attn.dat").read_bytes()
            coeff = rope[(n - 1)*256:n*256]
            qk = data[:4096]
            rotated = rotate(words(qk), words(coeff))
            cache = data[4608:4608 + n * KV_WIDTH]
            current = cache[-KV_WIDTH:]
            emit(f"rope-real-seq{n}", ROPE, 16, coeff + qk, label="C22-Prep S3-H2/KV8 input")
            emit(f"kv8-real-seq{n}", KV, 4, pack(rotated[HIDDEN:]) + data[4096:4608],
                 frozen=current, label="C22-Prep S3-H2/KV8 frozen C99")
            emit(f"gqa-real-seq{n}", GQA, n, pack(rotated[:HIDDEN]) + cache,
                 frozen=data[4608 + n * KV_WIDTH:], label="C22-Prep S3-H2/KV8 frozen C99")
        actual = (real / "s032-logits.dat").read_bytes()
        emit("top-real-151936", TOP, VOCAB, actual, arg=1, label="C22-Prep S3-H2/KV8 logits")
    (directory / "vectors.json").write_text(json.dumps(docs, indent=2) + "\n")


def verify(directory, rom):
    docs = json.loads((directory / "vectors.json").read_text())
    for row in docs:
        p = directory / "vectors" / row["case"]
        data = p.with_suffix(".in.bin").read_bytes()
        expected = p.with_suffix(".out.bin").read_bytes()
        gold, checkpoints = evaluate(data, rom)
        if gold != expected or sha(data) != row["input_sha256"] or sha(expected) != row["output_sha256"]:
            raise ValueError(f"fixture mismatch: {row['case']}")
        if checkpoints is not None and checkpoints != json.loads(p.with_suffix(".checkpoints.json").read_text()):
            raise ValueError(f"GQA checkpoint mismatch: {row['case']}")
    print(f"Python checker: {len(docs)}/{len(docs)} fixtures exact")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("generate", "verify"))
    ap.add_argument("directory", type=Path)
    ap.add_argument("--real", type=Path)
    args = ap.parse_args()
    rom = words((args.directory / "exp-q24-le.bin").read_bytes(), signed=False)
    if len(rom) != 4097 or rom[0] != Q24 or any(a < b for a, b in zip(rom, rom[1:])):
        raise ValueError("invalid EXP table")
    if args.action == "generate":
        rope = (args.directory / "rope-q16-le.bin").read_bytes()
        if len(rope) != 2048 * 256:
            raise ValueError("invalid RoPE table")
        generate(args.directory, rom, rope, args.real)
    verify(args.directory, rom)


if __name__ == "__main__":
    main()
