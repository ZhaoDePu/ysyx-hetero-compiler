"""P3-M4 timed DeltaNet variants built from the C39 bit-exact macro."""
import argparse
from pathlib import Path
import shutil

from tools.c34.layers import asm
from tools.c37.abi import check_macro
from tools.c38.schedule import CACHED_DN, PAIR_CAST, decode, desc
from tools.c39.turbo import recurrence
from tools.vc_asm import disassemble

COLD_ENTRY = 320


def lines():
    return disassemble(recurrence(), {"ordered": 0}).splitlines()[1:-1]


def replace(code, old, new):
    where = code.index(old[0])
    if code[where:where+len(old)] != old:
        raise ValueError("unexpected C39 recurrence")
    code[where:where+len(old)] = new


def simd16():
    code = lines()
    start = code.index("LOOP work")
    code.insert(start, "CONST s4 0x3f80")
    for acc, other in (("s3", "v1"), ("s5", "v2")):
        replace(code, [f"CONST {acc} 0x0", "LOOP 0x8"],
                ["EXEC v3 s4 s4 s4 11 0 0", "LOOP 8"])
        replace(code, [
            f"EXEC s4 v0 {other} s0 0x9 0x0 0x0",
            f"EXEC {acc} {acc} s4 s0 0x0 0x0 0x0", "AGAIN",
        ], [f"EXEC v3 v0 {other} v3 2 0 0", "AGAIN",
            f"EXEC {acc} v3 s4 s4 9 0 0"])
    return asm("striped_dn", code)


def cold():
    code = lines()
    # Board loader clears the entire working pool before pos=0. With finite
    # K and nonnegative finite alpha, dot(+0, K) starts and finishes at +0.
    # Retain the SUB-equivalent MAC and the separate beta multiplication.
    start = code.index("CONST s3 0x0")
    end = code.index("EXEC s3 s6 s3 s2 0x2 0x0 0x0")
    code[start:end] = ["CONST s3 0"]
    replace(code, ["LOAD v0 0x7", "ROWLOAD v1 0x0 0x0", "LOAD v2 0x4",
                   "EXEC v1 v1 s3 s0 0x1 0x0 0x0", "EXEC v0 v0 s0 v1 0x2 0x0 0x0"],
            ["ROWLOAD v1 0 0", "LOAD v2 4", "EXEC v0 v1 s3 s4 2 0 0"])
    code.insert(code.index("EXEC s3 s6 s3 s2 0x2 0x0 0x0")+1, "CONST s2 0")
    code[code.index("EXEC v0 v1 s3 s4 2 0 0")] = "EXEC v0 v1 s3 s2 2 0 0"
    return asm("cold_dn", code)


def patched(rom, mode):
    rom=bytearray(rom)
    start=4*CACHED_DN
    end=start+len(recurrence())
    if rom[start:end]!=recurrence():
        raise ValueError("expected C39 resident recurrence")
    for entry, code, limit in ((CACHED_DN,simd16(),COLD_ENTRY),) if mode=="simd16" else (
            (COLD_ENTRY,cold(),PAIR_CAST),):
        check_macro(code)
        a=entry*4
        z=limit*4
        if a+len(code)>z or any(rom[max(end,a):z]):
            raise ValueError("microcode slot overlaps an existing macro")
        rom[a:z]=code.ljust(z-a,b"\0")
    return bytes(rom)


def guard_cold_dispatch(source):
    """Reject an image if a non-recurrence VC record shares the NPC low PC."""
    dictionary=(source/"dictionary.bin").read_bytes()
    by_recipe={}
    for name in ("dn","attn","head","history"):
        rows=decode(dictionary,(source/(name+".recipe")).read_bytes())
        hits=[x for x in rows if x.kind in (132,135,136,137) and desc(x)&511==CACHED_DN]
        if any(x.kind!=132 or x.words[0]!=0xfffd0100 or desc(x)>>64 for x in hits):
            raise ValueError("VC record collides with the cold dispatch entry")
        by_recipe[name]=len(hits)
    if by_recipe!={"dn":16,"attn":0,"head":0,"history":0}:
        raise ValueError("cold dispatch requires the audited 16-head recipe")


def build(source, out, mode):
    if mode=="strict":
        guard_cold_dispatch(source)
    out.mkdir()
    excluded={"vc.bin","npc.bin","npc.elf","load.bin","tcm.json"}
    for entry in source.iterdir():
        if entry.name in excluded:
            continue
        shutil.copyfile(entry,out/entry.name)
    (out/"vc.bin").write_bytes(patched((source/"vc.bin").read_bytes(),mode))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--mode",choices=("strict","simd16"),required=True)
    build(**vars(p.parse_args()))
