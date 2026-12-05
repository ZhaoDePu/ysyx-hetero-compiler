"""Bit-exact Gen2.2 native KV8 import using I2F.Q16 and integer lane scatter."""
import argparse
from pathlib import Path
import struct

from tools.c35 import history, online
from tools.c37.abi import check_macro, i2f
from tools.c34.layers import asm
from tools.vc_asm import disassemble

UNPACK = 680
TRANSPOSE = 711
GQA = 729
FINISH = 760
SLOT = 1 << 20
HISTORY_CONST = SLOT - 65536


def unpack():
    # With the desired byte in bits [31:24], the sign of x<<8 selects
    # the half of the lower 24 bits. Centering keeps the rounded value
    # at least 1/4 away from a rounding tie, including at int32 extrema.
    code = asm("kv8_signed", (
        "CONST s0 0", "CONST s1 0x3f80", "EXEC s1 s1 s1 s0 12 0 0",
        "EXEC s2 s1 s1 s0 3 0 0", "EXEC s2 s2 s2 s0 4 0 0",
        "EXEC s2 s2 s2 s0 4 0 0", "EXEC s2 s2 s2 s0 4 0 0",
        "CONST s3 0x3f00", "CONST s4 0x3f40", "CONST s5 0x3b80",
        "CONST s6 0x4b40",
        "LOOP work", "LOAD v0 0", "LOAD s7 1", "EXEC v0 v0 s7 s0 4 0 0",
        "EXEC v1 v0 s2 s0 4 0 0", "CONST s0 0xdead", "CONST s0 0xbeef",
        "EXEC v1 s0 v1 s0 11 0 0", "EXEC v1 v1 s0 s0 5 0 0",
        "EXEC v1 s3 v1 s0 14 0 0", "EXEC v1 v1 s4 s0 11 0 0",
        "EXEC v0 v0 s5 v1 2 0 0", "EXEC v0 v0 s6 s0 0 0 0",
        "EXEC v0 v0 s6 s0 11 0 0", "STORE v0 2", "AGAIN",
    ))
    native = struct.pack("<2I",i2f(1,1),i2f(0,0))
    markers = struct.pack("<2I",0x4800dead,0x4800beef)
    if code.count(markers)!=1:
        raise ValueError("missing native conversion insertion point")
    return code.replace(markers,native)



def transpose():
    return asm("kv8_scatter", (
        "CONST s0 0", "LOOP work", "LOAD v0 3", "LOAD v1 4",
        "EXEC s1 v0 v1 s0 9 0 0", "EXEC v4 s0 s0 s0 3 0 0",
        "LOOP 16", "LOAD v0 0", "LOAD v1 1", "EXEC s2 v0 v1 s0 9 0 0",
        "LOAD v2 2", "EXEC v4 s2 v2 v4 4 0 0", "AGAIN",
        "EXEC v4 v4 s1 s0 1 0 0", "STORE v4 5", "AGAIN",
    ))


def attention_update():
    old = disassemble(online.microcode()["update"],{"update":0}).splitlines()[1:-1]
    at = old.index("EXEC v0 v0 s4 s7 0x1 0x0 0x0")
    if old[at:at+3] != ["EXEC v0 v0 s4 s7 0x1 0x0 0x0",
                         "EXEC v1 v1 s5 s7 0x1 0x0 0x0",
                         "EXEC v0 v0 v1 s7 0x0 0x0 0x0"]:
        raise ValueError("unexpected Wave2 online update")
    # The frozen MAC rounds the product before the add. Preserve its
    # left operand (old mix times keep) and the chronological recurrence.
    old[at:at+3] = [old[at+1],"EXEC v0 v0 s4 v1 2 0 0"]
    return asm("attn_update_ordered",old)


def patch_rom(rom):
    dst = bytearray(rom)
    old = history.microcode()
    for start, limit, before, after in (
        (UNPACK, TRANSPOSE, old["unpack"], unpack()),
        (TRANSPOSE, GQA, old["transpose"], transpose()),
        (GQA, FINISH, online.microcode()["update"], attention_update()),
    ):
        lo, hi = start*4, limit*4
        if dst[lo:hi] != before.ljust(hi-lo,b"\0") or len(after)>hi-lo:
            raise ValueError("KV8 macro slot differs from C40")
        check_macro(after)
        dst[lo:hi] = after.ljust(hi-lo,b"\0")
    return bytes(dst)


def patch_constants(data):
    dst = bytearray(data)
    shift,pick,scatter = history.constants()
    old = shift+pick+scatter
    new = struct.pack(f"<{len(scatter)//4}I",*(1-x for (x,) in struct.iter_unpack("<I",scatter)))
    for layer in range(3,24,4):
        lo,hi = layer*SLOT+HISTORY_CONST,(layer+1)*SLOT
        if dst.count(old,lo,hi)!=4:
            raise ValueError("each attention layer must contain four canonical KV8 scatter tables")
        for _ in range(4):
            at = dst.index(old,lo,hi)+len(shift)+len(pick)
            dst[at:at+len(new)] = new
    return bytes(dst)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case",type=Path)
    a=parser.parse_args()
    rom=a.case/"vc.bin"
    constants=a.case/"constants.bin"
    new_rom=patch_rom(rom.read_bytes())
    new_constants=patch_constants(constants.read_bytes())
    rom.write_bytes(new_rom)
    constants.write_bytes(new_constants)


if __name__=="__main__":
    main()
