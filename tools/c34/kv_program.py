"""Tile-native G256 KV8 encoder with a live dequantized attention view."""
import struct

from tools.c33.quant import OP
from tools.vc_asm import assemble

STRIDE = 1024
SLOT_SHIFT = 4
CACHE_ROWS = 4


def constants():
    data = bytearray()
    for pair in range(8):
        v = [0.] * 16
        v[2*pair:2*pair+2] = [1., 256.]
        data.extend(struct.pack("<16f", *v)*16)
    for word in range(4):
        for row in range(16):
            active = word+4*(row % 4)
            data.extend(struct.pack("<16I", *(0 if i==active else 1 for i in range(16))))
    return bytes(data)


def program():
    lines = ["@kv8", "CONST s0 0", "CONST s5 0x3f80", "CONST s4 0x4b00", "CONST s1 0"]

    def c(r, value):
        word, = struct.unpack("<I", struct.pack("<f", value))
        if word & 65535:
            raise ValueError(f"{value} is not a VC constant")
        lines.append(f"CONST {r} {word>>16}")

    def ex(op, d, a, b="s0", v="s0"):
        if op=="tail" and d.startswith("s"):
            ex(op, "v7", a, b, v)
            ex("rmax", d, "v7")
        else:
            lines.append(f"EXEC {d} {a} {b} {v} {OP[op]} {2 if op=='rcp' else 0} 0")

    lines += ["LOOP 4", "LOOP 4", "LOAD v0 0"]
    ex("sub", "v1", "s0", "v0")
    ex("max", "v1", "v0", "v1")
    ex("rmax", "s6", "v1")
    ex("max", "s1", "s1", "s6")
    lines += ["AGAIN", "AGAIN"]
    c("s3", 65536)
    ex("mul", "s6", "s1", "s3")

    c("s2", 1)
    for k in (7, 14, 21):
        c("s3", 2**-k)
        ex("add", "s2", "s2", "s3")
    c("s3", 2**-7)
    ex("mul", "s2", "s2", "s3")
    ex("mul", "s2", "s6", "s2")
    ex("add", "s2", "s2", "s4")
    ex("sub", "s2", "s2", "s4")
    c("s3", 127)
    ex("mul", "s7", "s2", "s3")
    ex("sub", "s6", "s6", "s7")
    c("s3", 63.5)
    ex("max", "s7", "s6", "s3")
    ex("sub", "s7", "s7", "s6")
    ex("tail", "s7", "s5", "s7")
    ex("add", "s2", "s2", "s7")
    c("s3", -63.5)
    ex("max", "s7", "s6", "s3")
    ex("sub", "s7", "s7", "s6")
    ex("tail", "s7", "s5", "s7")
    ex("add", "s2", "s2", "s7")
    ex("sub", "s2", "s2", "s5")
    ex("max", "s1", "s2", "s5")
    c("s3", 2**-16)
    ex("mul", "s6", "s1", "s3")
    lines.append("STORE s6 2")
    ex("rcp", "s2", "s1")

    lines.append("LOOP 4")
    ex("iadd", "v6", "s0", "s0")
    lines += ["LOOP 4", "LOAD v0 0"]
    ex("sub", "v1", "s0", "v0")
    ex("max", "v2", "v0", "v1")
    c("s3", 65536)
    ex("mul", "v2", "v2", "s3")
    ex("a8", "v3", "v2", "s2")
    ex("iadd", "v3", "v3", "s4")
    ex("sub", "v3", "v3", "s4")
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
    c("s3", -127)
    ex("sub", "v3", "s0", "v3")
    ex("max", "v3", "v3", "s3")
    ex("sub", "v3", "s0", "v3")

    ex("max", "v1", "v0", "s0")
    ex("tail", "v1", "v3", "v1")
    ex("sub", "v4", "v3", "v1")
    ex("sub", "v4", "v4", "v1")
    ex("mul", "v5", "v0", "s0")
    ex("tail", "v5", "v5", "v3")
    c("s3", 2**-16)
    ex("mul", "v0", "s1", "s3")
    ex("mul", "v0", "v4", "v0")
    ex("iadd", "v0", "v0", "v5")
    lines.append("STORE v0 1")
    ex("tail", "v5", "s5", "v1")
    ex("sub", "v5", "s5", "v5")
    c("s3", 256)
    ex("mul", "v5", "v5", "s3")
    ex("add", "v3", "v4", "v5")

    lines.append("CONST s3 0x0080")
    c("s6", 2**-23)
    ex("mul", "s3", "s3", "s6")
    ex("mul", "v3", "v3", "s3")
    lines.append("CONST s3 1")
    for word in range(4):
        lines.append(f"LOAD v1 {3+2*word}")
        ex("dot", "s6", "v3", "v1")
        lines.append(f"LOAD v1 {4+2*word}")
        ex("dot", "s7", "v3", "v1")
        ex("imac", "s6", "s7", "s3", "s6")
        lines.append(f"LOAD v1 {11+word}")
        ex("tail", "v5", "s6", "v1")
        ex("iadd", "v6", "v6", "v5")
    lines += ["AGAIN", "STORE v6 15", "AGAIN", "END"]
    return assemble("\n".join(lines))[0]
