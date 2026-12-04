"""SC-free G64 pack using frozen VC arithmetic, line I/O, and TMA relayout.

The whole kernel is vector VC microcode. The NPC issues moves and compute
descriptors only. Supported input of this lowering is finite binary32 with
magnitude <= 128. The host oracle exposes the complete existing G64 contract.
"""
from dataclasses import dataclass
import math
import struct

from tools.vc_asm import assemble

LINE = 64
ROWS_PER_GROUP = 8
MAX_GROUPS = 96
OP = {"add": 0, "mul": 1, "iadd": 3, "imac": 4, "max": 5, "rcp": 6,
      "rmax": 8, "dot": 9, "sub": 11, "a8": 12, "tail": 14}


@dataclass(frozen=True)
class Oracle:
    step: int
    half: int
    panel: bytes

    @classmethod
    def from_values(cls, values):
        if len(values) != 64:
            raise ValueError("expected one G64 input")
        fp = struct.unpack("<64f", struct.pack("<64f", *values))
        if not all(math.isfinite(x) for x in fp):
            raise ValueError("nonfinite G64 input")
        m = [min(2147483584, math.floor(abs(x) * 65536 + .5)) for x in fp]
        step = max(1, (max(m) + 63) // 127)
        q = bytes((-1 if x < 0 else 1) * min(127, (v + step // 2) // step) & 255
                  for x, v in zip(fp, m))
        scale, = struct.unpack("<H", struct.pack("<e", step * 2**-16))
        return cls(step, scale, b"".join(q[i:i+8].ljust(LINE, b"\0") for i in range(0, 64, 8)))


@dataclass(frozen=True)
class Layout:
    groups: int

    def __post_init__(self):
        if not 1 <= self.groups <= MAX_GROUPS:
            raise ValueError("G64 geometry outside tested tile bounds")

    @property
    def shift(self):
        return (self.groups * ROWS_PER_GROUP - 1).bit_length()

    @property
    def slot_bytes(self):
        return LINE << self.shift

    @property
    def size(self):
        return 9 * self.slot_bytes

    def offset(self, slot):
        if not 0 <= slot < 9:
            raise ValueError("invalid G64 slot")
        return slot * self.slot_bytes

    def constants(self):
        # Four DOT pairs in the low or high eight positions, selected by
        # the alternating duplicate row. The last two slots select words
        # 0 and 1 of each A panel. Their other lanes remain zero.
        result = []
        blocks = self.slot_bytes // (2 * LINE)
        for pair in range(4):
            scatter = []
            for phase in range(2):
                values = [0.0] * 16
                values[2*pair + 8*phase] = 1.0
                values[2*pair + 8*phase + 1] = 256.0
                scatter.append(struct.pack("<16f", *values))
            result.append(b"".join(scatter) * blocks)
        for lane in (0, 1):
            result.append(struct.pack("<16I", *(0 if lane == i else 1 for i in range(16)))
                          * (2 * blocks))
        return b"".join(result)


def program():
    lines = ["@g64", "CONST s0 0", "CONST s5 0x3f80", "CONST s4 0x4b00"]

    def const(dest, number):
        word, = struct.unpack("<I", struct.pack("<f", number))
        if word & 65535:
            raise ValueError(f"CONST cannot represent {number}")
        lines.append(f"CONST {dest} {word >> 16}")

    def ex(op, dest, a, b="s0", c="s0"):
        if op == "tail" and dest.startswith("s"):
            # Scalar TAIL is a horizontal sum. A broadcast condition
            # needs a lane value, so reduce the identical lanes by max.
            lines.append(f"EXEC v7 {a} {b} {c} {OP[op]} 0 0")
            lines.append(f"EXEC {dest} v7 s0 s0 {OP['rmax']} 0 0")
        else:
            lines.append(f"EXEC {dest} {a} {b} {c} {OP[op]} {2 if op == 'rcp' else 0} 0")

    def quantized_magnitude(mag, out, impl, step):
        # Add 128 to round to the Q16 grid (ties even), then advance
        # the even-round-down half case by one Q16 unit.
        const(step, 128)
        ex("add", out, mag, step)
        ex("sub", out, out, step)
        ex("sub", impl, mag, out)
        const(step, 2**-17)
        ex("sub", impl, impl, step)
        const(step, 2**-16)
        ex("tail", impl, step, impl)
        ex("add", out, out, impl)

    lines += ["LOOP work", "CONST s1 0", "LOOP 8", "LOAD s6 3", "SKIPZ s6 5", "LOAD v0 0"]
    ex("sub", "v1", "s0", "v0")
    ex("max", "v1", "v0", "v1")
    ex("rmax", "s6", "v1")
    ex("max", "s1", "s1", "s6")
    lines += ["AGAIN"]
    quantized_magnitude("s1", "s6", "s7", "s3")
    const("s3", 65536)
    ex("mul", "s6", "s6", "s3")

    # Seed the step using a binary32 reciprocal of 127. Integer
    # residuals correct the two adjacent rounding thresholds exactly.
    const("s2", 1)
    for k in (7, 14, 21):
        const("s3", 2**-k)
        ex("add", "s2", "s2", "s3")
    const("s3", 2**-7)
    ex("mul", "s2", "s2", "s3")
    ex("mul", "s2", "s6", "s2")
    ex("add", "s2", "s2", "s4")
    ex("sub", "s2", "s2", "s4")
    const("s3", 127)
    ex("mul", "s7", "s2", "s3")
    ex("sub", "s6", "s6", "s7")
    const("s3", 64)
    ex("max", "s7", "s6", "s3")
    ex("sub", "s7", "s7", "s6")
    ex("tail", "s7", "s5", "s7")
    ex("add", "s2", "s2", "s7")
    const("s3", -63)
    ex("max", "s7", "s6", "s3")
    ex("sub", "s7", "s7", "s6")
    ex("tail", "s7", "s5", "s7")
    ex("add", "s2", "s2", "s7")
    ex("sub", "s2", "s2", "s5")
    ex("max", "s1", "s2", "s5")

    # Emit binary16(step * 2^-16). Start in subnormal units, normalize
    # the significand until < 2048, and add 1024 per exponent increment.
    const("s3", 256)
    ex("mul", "s6", "s1", "s3")
    const("s7", 0)
    for shift in (8, 4, 2, 1):
        const("s2", 2048 << (shift-1))
        ex("max", "s3", "s6", "s2")
        ex("sub", "s3", "s3", "s6")
        ex("tail", "s3", "s5", "s3")
        lines.append("SKIPZ s3 4")
        const("s2", 2**-shift)
        ex("mul", "s6", "s6", "s2")
        const("s2", 1024*shift)
        ex("add", "s7", "s7", "s2")
    ex("add", "s6", "s6", "s7")
    ex("add", "s6", "s6", "s4")
    lines.append("CONST s7 0xb500")
    ex("iadd", "s6", "s6", "s7")
    lines.append("STORE s6 2")
    ex("rcp", "s2", "s1")

    lines += ["LOOP 8", "LOAD s6 3", "SKIPZ s6 0"]
    skip_odd = len(lines) - 1
    lines.append("LOAD v0 0")
    ex("sub", "v1", "s0", "v0")
    ex("max", "v1", "v0", "v1")
    quantized_magnitude("v1", "v2", "v3", "s3")
    const("s3", 65536)
    ex("mul", "v2", "v2", "s3")
    ex("a8", "v3", "v2", "s2")
    ex("iadd", "v3", "v3", "s4")
    ex("sub", "v3", "v3", "s4")

    # RCP is only a seed. The exact two adjacent midpoints determine
    # the decision, including tie-away, using positive Q16 integers.
    ex("mul", "v4", "v3", "s1")
    ex("sub", "v2", "v2", "v4")
    ex("add", "v2", "v2", "v2")
    ex("max", "v4", "s1", "v2")
    ex("sub", "v4", "v4", "v2")
    ex("tail", "v4", "s5", "v4")
    ex("sub", "s3", "s0", "s1")
    ex("max", "v5", "s3", "v2")
    ex("sub", "v5", "v5", "v2")
    ex("tail", "v5", "s5", "v5")
    ex("add", "v3", "v3", "v4")
    ex("add", "v3", "v3", "v5")
    ex("sub", "v3", "v3", "s5")
    const("s3", -127)
    ex("sub", "v3", "s0", "v3")
    ex("max", "v3", "v3", "s3")
    ex("sub", "v3", "s0", "v3")

    # Quantized negative magnitudes contribute 256 - 2*q to the
    # unsigned byte. Values rounded to zero always contribute zero.
    ex("max", "v0", "v0", "s0")
    ex("tail", "v0", "v3", "v0")
    ex("tail", "v1", "s5", "v0")
    ex("sub", "v1", "s5", "v1")
    const("s3", 256)
    ex("mul", "v1", "v1", "s3")
    ex("sub", "v3", "v3", "v0")
    ex("sub", "v3", "v3", "v0")
    ex("add", "v3", "v3", "v1")

    # Work in binary32 subnormal units. The two-term DOTs add at
    # most 65535 ulps, preserving every integer bit. IMAC joins the
    # two halfwords modulo 2^32, and TAIL inserts each packed word.
    lines.append("CONST s3 0x0080")
    const("s6", 2**-23)
    ex("mul", "s3", "s3", "s6")
    ex("mul", "v3", "v3", "s3")
    # The odd duplicate line reuses the already quantized values.
    lines.append("ROWSTORE v3 1 0")
    lines[skip_odd] = f"SKIPZ s6 {len(lines)-skip_odd-1}"
    lines.append("ROWLOAD v3 1 0")
    lines.append("CONST s3 1")
    for word, (lo, hi) in enumerate(((3, 4), (5, 6))):
        lines.append(f"LOAD v1 {lo}")
        ex("dot", "s6", "v3", "v1")
        lines.append(f"LOAD v1 {hi}")
        ex("dot", "s7", "v3", "v1")
        ex("imac", "s6", "s7", "s3", "s6")
        lines.append(f"LOAD v1 {7+word}")
        ex("tail", f"v{4+word}", "s6", "v1")
    ex("iadd", "v4", "v4", "v5")
    lines += ["STORE v4 1", "AGAIN", "AGAIN", "END"]
    blob, _ = assemble("\n".join(lines))
    return blob
