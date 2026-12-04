
"""Re-emit a C30 real QKV fixture with unrestricted Q16 conversion."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct

from firmware.gen2_npc.build import HEADER, link_text, push
from tools.c30.projection import OUT
from tools.c31.q16 import assemble_macro, binary32

# Approximately 58,700 cycles per 12-vector VC job on A13/P2C.
# This fits the frozen 16-bit VQ inactivity watchdog with room for Bond.
CAST_LINES = 12


def adapt(original, npc_object, dst):
    meta = json.loads((original/"case.json").read_bytes())
    raw_path = original/"golden.s32"
    raw = (raw_path if raw_path.exists() else original/"ddr_expected.bin").read_bytes()
    expected = (original/"golden.fp32").read_bytes()
    if hashlib.sha256(expected).hexdigest()!=meta["golden_fp32_sha256"] or len(raw)!=len(expected):
        raise ValueError("C30 source projection hash or geometry mismatch")
    if any(binary32(a)!=b for (a,),(b,) in zip(struct.iter_unpack("<i",raw),struct.iter_unpack("<I",expected))):
        raise ValueError("C30 raw and FP32 output disagree")
    fixture = (original/"npc.bin").read_bytes()
    if len(raw)%128 or (not raw_path.exists() and hashlib.sha256(raw).hexdigest()!=meta["golden_sha256"]):
        raise ValueError("raw projection extent or identity mismatch")
    tiles, = struct.unpack_from("<I",fixture,HEADER+384)
    lines = len(raw)//64
    if lines!=2*tiles or not 1<=tiles<=192 or tiles!=meta["tiles"]:
        raise ValueError("C30 projection is outside the accepted geometry")
    records=[]
    for line in range(0,lines,CAST_LINES):
        count=min(CAST_LINES,lines-line)
        d=count<<9 | 0xffff<<18 | (OUT+line*64)<<34 | 8<<56
        records.append(push(4,d))
    code=link_text(npc_object)
    npc=code.ljust(HEADER,b"\0")+fixture[HEADER:HEADER+388]
    npc+=struct.pack("<I",len(records))+b"".join(records)
    npc=npc.ljust((len(npc)+63)//64*64,b"\0")
    micro,_=assemble_macro()
    meta.update(code_bytes=len(code),tcm_bytes=len(npc),vc=len(records),vc_bytes=len(micro),
                cast_lines_per_job=CAST_LINES,cast_input_domain="all s32",
                push_count=2*tiles+2+len(records),golden_sha256=meta["golden_fp32_sha256"])
    dst.mkdir(parents=True,exist_ok=False)
    for name in ("ddr_init.bin","mailbox_expected.bin"):
        shutil.copyfile(original/name,dst/name)
    (dst/"ddr_expected.bin").write_bytes(expected)
    (dst/"npc.bin").write_bytes(npc)
    (dst/"vc.bin").write_bytes(micro)
    (dst/"case.json").write_text(json.dumps(meta,indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("original","npc_object","out"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    adapt(a.original,a.npc_object,a.out)


if __name__=="__main__":
    main()
