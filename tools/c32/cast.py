
"""Keep the audited 40 B path and add a per-line exact guard for general inputs."""
import argparse
import json
from pathlib import Path
import struct

from tools.c31.q16 import binary32
from tools.c32.model import FAST_MIN, FAST_MAX
from tools.vc_asm import assemble

ROOT=Path(__file__).resolve().parents[2]
CHECK="""
CONST s7 0x0040
EXEC v6 v0 s7 s6 3 0 0
EXEC v6 v6 s3 s6 3 0 0
EXEC v7 v6 s0 s6 3 0 0
EXEC v6 v6 s1 v7 4 0 0
CONST s7 0xffc0
EXEC v7 v0 s7 s6 3 0 0
EXEC v7 v7 s3 s6 3 0 0
EXEC v5 v7 s0 s6 3 0 0
EXEC v7 v5 s1 v7 4 0 0
EXEC v7 v7 s0 s6 3 0 0
EXEC v6 v6 v7 s6 3 0 0
EXEC s7 v6 v6 v6 8 0 0
""".strip().splitlines()
FAST="""
EXEC v3 v0 s4 s6 3 0 0
EXEC v3 v3 s4 s6 11 0 0
EXEC v3 v3 s5 s6 1 0 0
""".strip().splitlines()


def guarded():
    lines=(ROOT/"tools/c31/q16.vcs").read_text().splitlines()
    setup=lines[lines.index("@Q16_TO_FP32")+1:lines.index("LOOP work")]
    slow=lines[lines.index("LOAD v0 0")+1:lines.index("STORE v3 0")]
    return "\n".join(["@Q16_TO_FP32_GUARDED",*setup,"LOOP work","LOAD v0 0",*CHECK,
                      f"SKIPZ s7 {len(slow)+1}",*slow,f"SKIPZ s6 {len(FAST)}",*FAST,
                      "STORE v3 0","AGAIN","END"])+"\n"


def program(mode):
    if mode=="guarded":
        return assemble(guarded())
    path=ROOT/("tools/c30/projection_q16.vcs" if mode=="fast" else "tools/c31/q16.vcs")
    return assemble(path.read_text())


def fixtures(out,mode):
    blob,entries=program(mode)
    safe=[i for i in (FAST_MIN,FAST_MIN+1,FAST_MAX,-1,0,1,-65536,65536)]*2
    mixed=[-2**31,2**31-1,FAST_MIN-1,FAST_MAX+1,16777217,16777219,-16777219,0]+safe[:8]
    vectors=[safe,safe[::-1]] if mode=="fast" else [safe,mixed,safe[::-1],mixed[::-1]]
    out.mkdir(parents=True,exist_ok=True)
    (out/"vc.bin").write_bytes(blob)
    (out/"code.hex").write_text("".join(f"{w:08x}\n" for(w,) in struct.iter_unpack("<I",blob)))
    for name,fmt in (("input",lambda x:x&0xffffffff),("expected",binary32)):
        (out/f"{name}.hex").write_text("".join("".join(f"{fmt(x):08x}" for x in row[::-1])+"\n" for row in vectors))
    meta=dict(code_bytes=len(blob),words=len(blob)//4,rows=len(vectors),entries=entries,mode=mode)
    (out/"case.json").write_text(json.dumps(meta,indent=2)+"\n")
    return meta


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    for mode in ("fast","guarded","wide"):
        print(json.dumps(fixtures(args.out/mode,mode)))


if __name__=="__main__":
    main()
