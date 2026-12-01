"""Generate or check Phase 23 VC vectors using only Python's standard library."""
import argparse
from math import cos, exp, isqrt, sin
from pathlib import Path
from random import Random
import struct

Q16, Q24, LIMIT = 1 << 16, 1 << 24, 1 << 26
D, H, G, SW = 128, 1536, 64, 8960
LUT = [round(Q24 * exp(-i / 256)) for i in range(4097)]


def rounded(x, d):
    n = (abs(x) + d // 2) // d
    return -n if x < 0 else n


def bounded(x):
    return max(-LIMIT, min(LIMIT, x))


def codes(xs):
    step = max(1, (max(map(abs, xs)) + 63) // 127)
    return [max(-127, min(127, rounded(x, step))) for x in xs], step


def quantize(xs):
    pairs = [codes(xs[i:i+G]) for i in range(0, len(xs), G)]
    return b"".join(struct.pack("<64b", *levels) for levels, _ in pairs), words(s for _, s in pairs)


def exp_neg(delta):
    if delta >= 16 * Q16:
        return 0
    pos, frac = divmod(delta, 256)
    return (LUT[pos] * (256 - frac) + LUT[pos+1] * frac + 128) >> 8


def swiglu(gate, up):
    def one(g, u):
        e = exp_neg(abs(g))
        return bounded(rounded(rounded(g * (Q24 if g >= 0 else e), Q24 + e) * u, Q16))

    return [one(g, u) for g, u in zip(gate, up)]


def rope(x, angles):
    out = []
    for at in range(0, len(x), D):
        a, b = x[at:at+64], x[at+64:at+D]
        out.extend(bounded(rounded(c*u-s*v, Q16)) for (c, s), u, v in zip(angles, a, b))
        out.extend(bounded(rounded(s*u+c*v, Q16)) for (c, s), u, v in zip(angles, a, b))
    return out


def words(xs):
    return b"".join(struct.pack("<i", x) for x in xs)


def make_kv(xs):
    levels, step = codes(xs)
    return struct.pack("<128bI", *levels, step)


def gqa(q, cache, valid):
    # Dense mathematical oracle finds the same global maximum across all tiles.
    out = []
    for head in range(12):
        group = head // 6
        vec = q[head * D:(head + 1) * D]
        keys = cache[group][:valid]
        vals = cache[2 + group][:valid]
        scores = [rounded(sum(a*b for a, b in zip(vec, k[:-1])) * k[-1], 741455)
                  for k in keys]
        peak = max(scores)
        coeff = [exp_neg(peak - score) for score in scores]
        denom = sum(coeff)
        gain = [c * v[-1] for c, v in zip(coeff, vals)]
        out.extend(bounded(rounded(sum(x*y for x, y in zip(channel, gain)), denom))
                   for channel in tuple(zip(*vals))[:-1])
    return out


def generate():
    r = Random(23015)

    def sample(n, peak):
        return [r.randint(-peak, peak) for _ in range(n)]

    yield "exp.u32", words(LUT)
    for n in (896, 1536, 2048):
        src = sample(n, LIMIT)
        gamma = sample(n, 2 * Q16)
        if n == 1536:
            # Exercise both signs and a true RMS square sum wider than 64 bits.
            src[:5] = [-(1 << 31), (1 << 31) - 1, 1 << 30, -(1 << 30), -(1 << 31)]
        denom = isqrt(sum(v * v for v in src) // n + 4295)
        y = [bounded(rounded(x * g, denom)) for x, g in zip(src, gamma)]
        a, scale = quantize(y)
        for suffix, value in (("x", words(src)), ("gamma", words(gamma)),
                              ("q16", words(y)), ("a8", a), ("scale", scale)):
            yield f"rms-{n}.{suffix}", value

    gate, up = sample(SW, 20 * Q16), sample(SW, 10 * Q16)
    gate[4478:4482] = [-16 * Q16, -1, 0, 16 * Q16]
    y = swiglu(gate, up)
    a, scale = quantize(y)
    for key, value in (("gate", words(gate)), ("up", words(up)), ("q16", words(y)),
                       ("a8", a), ("scale", scale)):
        yield f"swiglu.{key}", value

    angles = [(round(Q16 * cos(1271 / 1000000**(i/64))),
               round(Q16 * sin(1271 / 1000000**(i/64)))) for i in range(64)]
    q, k, v = sample(H, Q16), sample(2*D, Q16), sample(2*D, Q16)
    rq, rk = rope(q, angles), rope(k, angles)
    yield "rope.trig", words(x for pair in angles for x in pair)
    yield "rope.q", words(q)
    yield "rope.k", words(k)
    yield "kv.v", words(v)
    yield "rope.q16.q", words(rq)
    yield "rope.q16.k", words(rk)
    yield "kv.token", b"".join(make_kv(x[i:i+D]) for x in (rk, v) for i in (0, D))

    records = [tuple(make_kv(sample(D, Q16)) for _ in range(4)) for _ in range(2048)]
    # The last token is constructed to exercise global max across tiles.
    records[-1] = (make_kv(rq[:D]), make_kv(rq[H//2:H//2+D]), *records[-1][2:])
    yield "kv.pool", b"".join(part for record in records for part in record)
    cache = tuple(tuple(struct.unpack("<128bI", t) for t in plane) for plane in zip(*records))
    for n in (32, 480, 481, 2048):
        yield f"gqa-{n}.q16", words(gqa(rq, cache, n))

    # All three logits exceed the old residual clamp and have distinct scores.
    # A clamp before subtraction would average all value records instead.
    big_q = [v for _ in range(12) for v in (72 * Q16, *([0] * 127))]
    keys = [(x, *([0] * 127), 3 * Q16) for x in (122, 125, 127)]
    values = [(x, *([0] * 127), Q16) for x in (1, 4, 8)]
    wide = (keys, keys, values, values)
    yield "gqa-wide.q", words(big_q)
    yield "gqa-wide.kv", b"".join(struct.pack("<128bI", *rec) for row in zip(*wide) for rec in row)
    yield "gqa-wide.q16", words(gqa(big_q, wide, 3))



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if not args.check:
        args.directory.mkdir(parents=True, exist_ok=True)
    for name, data in generate():
        target = args.directory / name
        if args.check:
            if target.read_bytes() != data:
                raise ValueError(f"{target} differs from independent oracle")
        else:
            target.write_bytes(data)
        print(f"{name} {len(data)} B PASS")


if __name__ == "__main__":
    main()
