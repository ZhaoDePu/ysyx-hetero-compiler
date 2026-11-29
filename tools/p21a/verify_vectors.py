#!/usr/bin/env python3
"""Read P21AVEC1 fixtures, check the independent integer oracle, or emit stress jobs."""
import argparse
from pathlib import Path
from random import Random
import struct
import subprocess

MAGIC = b"P21AVEC1"
BOUND = 1 << 26
MAX_A = (BOUND + 63) // 127
UINT32_MAX = (1 << 32) - 1


def rounded(n, divisor, ties_even):
    whole, rem = divmod(abs(n), divisor)
    up = 2 * rem > divisor or (2 * rem == divisor and (not ties_even or whole & 1))
    return -(whole + up) if n < 0 else whole + up


def output(src):
    if src[:8] != MAGIC or len(src) < 40:
        raise ValueError("invalid P21AVEC1 header")
    kind, width, groups, planes, bits, first, total, reserved = struct.unpack_from("<8I", src, 8)
    if not 1 <= width <= 128 or first + width > total or total > 151936 or reserved:
        raise ValueError("invalid tile extent")
    pos = 40

    def read(n, code):
        nonlocal pos
        words = struct.unpack_from(f"<{n}{code}", src, pos)
        pos += n * 4
        return words

    if kind == 2:
        if (groups, planes, bits) != (0, 0, 0):
            raise ValueError("invalid Top-1 header")
        q16 = read(width, "i")
        if any(abs(x) > BOUND for x in q16):
            raise ValueError("logits outside Q16 clip interval")
        words = []
        for suppress in (False, True):
            indices = (j for j in range(width) if not suppress or first + j not in (151643, 151645))
            index = min(indices, key=lambda j: (-q16[j], j), default=None)
            words.extend((UINT32_MAX, 0) if index is None else (first + index, q16[index] & UINT32_MAX))
        words += [0] * 4
        data = struct.pack("<8I", *words)
    else:
        if kind not in (0, 1) or not groups or groups > 76 or bits not in (4, 8):
            raise ValueError("invalid projection mode")
        if kind == 0 and planes != 1:
            raise ValueError("ordinary Group-Scale has one plane")
        if kind == 1 and (bits != 4 or groups > 14 or planes not in (1, 2) or
                          width % 16 or first % 16):
            raise ValueError("invalid Block-16 shape")
        columns = width // 16 if kind else width
        dots = read(planes * groups * width, "i")
        activations = read(groups, "I")
        weights = read(groups * columns, "I")
        if max(map(abs, dots)) > 64 * 127 * (1 << (bits - 1)) or not all(1 <= a <= MAX_A for a in activations):
            raise ValueError("input exceeds the contractual dot/scale bounds")
        if kind:
            equalizers, permutation = read(width, "I"), read(width, "I")
            if (not all(1 <= e <= 1 << 20 for e in equalizers) or max(weights) > BOUND or
                not min(weights) or max(permutation) >= total or len(set(permutation)) != width):
                raise ValueError("invalid Block-16 metadata")
            result = []
            for c in range(width):
                gains = [activations[g] * weights[g * columns + c // 16] for g in range(groups)]
                unit = 1 << (max(gains) - 1).bit_length()
                acc = 0
                for g, gain in enumerate(gains):
                    for p in range(planes):
                        coef = rounded(gain << (8 - p * 4), unit, True)
                        acc += rounded(dots[(p * groups + g) * width + c] * coef, 256, True)
                result.append(rounded(acc * unit * equalizers[c], 1 << 40, True))
        else:
            bias = read(width, "i")
            result = [bias[c] + sum(rounded(dots[g * width + c] * activations[g] * weights[g * width + c],
                                           1 << 24, False) for g in range(groups))
                      for c in range(width)]
        data = struct.pack(f"<{width}i", *(max(-BOUND, min(BOUND, x)) for x in result))
    if pos != len(src):
        raise ValueError("trailing data in vector")
    return data


def emit_stress(folder):
    rng = Random(0x21A)

    def save(name, shape, data):
        job = MAGIC + struct.pack("<8I", *shape, 0)
        job += struct.pack(f"<{len(data)}I", *(v & UINT32_MAX for v in data))
        (folder / f"{name}.job").write_bytes(job)
        (folder / f"{name}.gold").write_bytes(output(job))

    # Exact half-away at both signs, next to ties, endpoints and bias-driven clip.
    save("stress-group-ties", (0, 16, 1, 1, 8, 0, 16),
         [1, -1, 3, -3, 0, 2, -2, 7] * 2 + [1] +
         [(1 << 23)] * 14 + [UINT32_MAX, UINT32_MAX] + [0] * 14 + [BOUND, -BOUND])
    # Gains straddle powers of two. Odd/even signed half ties at both rounding stages.
    for n, (groups, scale, activation) in enumerate([(1, 1 << 20, 1024), (1, 1 << 20, 1536),
                                                      (2, 1 << 26, MAX_A), (14, 12345, 555)]):
        width, planes = 32, 1 + n % 2
        vals = [1, -1, 3, -3, 63, -63, 65, -65, 65024, -65024, 0, 2, -2, 127, -127, 15]
        dots = (vals * (width * groups * planes // len(vals)))
        weights = [scale, max(scale - 1, 1)] * groups
        equal = [1 << 16] * 16 + [(1 << 20) - 1] * 16
        save(f"stress-block-round-{n}", (1, width, groups, planes, 4, 64, 128),
             dots + [activation] * groups + weights + equal + list(reversed(range(64, 96))))
    for case in range(40):
        block = case % 2
        width = rng.choice((16, 32, 128))
        groups = rng.choice((1, 14)) if block else rng.choice((1, 14, 76))
        planes = rng.randint(1, 2) if block else 1
        bits = 4 if block else rng.choice((4, 8))
        dot_bound = 64 * 127 * (1 << (bits - 1))
        dots = [rng.randint(-dot_bound, dot_bound) for _ in range(width * groups * planes)]
        activations = [rng.choice((1, MAX_A, rng.randint(1, 8000))) for _ in range(groups)]
        columns = width // 16 if block else width
        weights = [rng.randint(1, (1 << 26) if block else UINT32_MAX) for _ in range(groups * columns)]
        tail = [rng.randint(1, 1 << 20) for _ in range(width)] + rng.sample(range(4864), width) if block else [
            rng.randint(-(1 << 31), (1 << 31) - 1) for _ in range(width)]
        save(f"stress-random-{case:02d}", (block, width, groups, planes, bits, 32, 4864),
             dots + activations + weights + tail)
    save("stress-top1-plain-stop", (2, 8, 0, 0, 0, 151640, 151936),
         [-4, -3, -3, 5, 3, 5, 3, -6])
    save("stress-top1-stop-only", (2, 1, 0, 0, 0, 151645, 151936), [7])
    save("stress-top1-negative-ties", (2, 16, 0, 0, 0, 151920, 151936), [-BOUND] * 16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vector_directory", type=Path)
    parser.add_argument("--add-stress", action="store_true")
    parser.add_argument("--c-checker", type=Path)
    args = parser.parse_args()
    if args.add_stress:
        emit_stress(args.vector_directory)
    cases = sorted(args.vector_directory.glob("*.job"))
    if not cases or len(cases) != len(list(args.vector_directory.glob("*.gold"))):
        raise SystemExit("missing or unpaired fixtures")
    expected = 0
    real = 0
    for case in cases:
        golden = case.with_suffix(".gold")
        data = output(case.read_bytes())
        if data != golden.read_bytes():
            raise SystemExit(f"{case.name} disagrees with independent Python oracle")
        if args.c_checker:
            subprocess.run([str(args.c_checker.resolve()), str(case), str(golden)], check=True)
        expected += len(data)
        real += case.name.startswith("l")
    print(f"P21A_VECTORS_PASS cases={len(cases)} real={real} stress={len(cases)-real}"
          f" golden_bytes={expected} c_checker={bool(args.c_checker)}")


if __name__ == "__main__":
    main()
