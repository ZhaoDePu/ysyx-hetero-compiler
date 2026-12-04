
"""Bind one live RMSNorm/G64 activation to all 192 W4 QKV windows."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from firmware.gen2_npc.build import HEADER, link_text, push
from tools.c30.schedule import tc, transfer
from tools.c32.cast import FAST_MAX, FAST_MIN, program
from tools.c32.g64_tile import ACT, B3, CFG, DDR, GROUPS, N, OUTPUT, TC_OUT, VC, WEIGHT, WINDOW

PITCH=65536


def bind(c31,probe,npc_object,lib_path,out):
    rms=c31/"layer-stages"/"l0-rms"
    pack=c31/"models"/"0.8B-f1-gen21.bin"
    m=json.loads(pack.with_suffix(".json").read_bytes())["matrices"][
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"]
    rows=m["rows"]
    assert (rows,m["cols"],m["group"],m["groups"])==(6144,N,64,GROUPS)
    tiles=rows//32
    init=bytes((probe/"ddr_init.bin").read_bytes()[:0x6000])
    out.mkdir(parents=True,exist_ok=False)
    normalized=np.fromfile(rms/"vc-oracle-slot2.bin","<f4")
    lib=ct.CDLL(str(lib_path))
    pfn=lib.c32_native_w4_raw
    pfn.argtypes=[ct.c_void_p,ct.c_uint,ct.c_uint,ct.c_uint,ct.c_void_p,ct.c_void_p]
    pfn.restype=None
    raw=np.empty(rows,np.int32)
    with pack.open("rb") as f,(out/"ddr_init.bin").open("wb") as stream:
        f.seek(m["offset"])
        body=f.read(WINDOW*tiles)
        if len(body)!=WINDOW*tiles:
            raise ValueError("short official packed tensor")
        pfn(ct.create_string_buffer(body),rows,N,64,normalized.ctypes.data,raw.ctypes.data)
        stream.write(init)
        for t in range(tiles):
            stream.seek((t+1)*PITCH)
            stream.write(body[t*WINDOW:(t+1)*WINDOW])
    lo,hi=int(raw.min()),int(raw.max())
    if lo<FAST_MIN or hi>FAST_MAX:
        raise ValueError("fixture cannot use unguarded fast conversion")
    fp=(raw.astype(np.float32)*np.float32(2**-16)).tobytes()
    (out/"ddr_expected.bin").write_bytes(fp)
    (out/"mailbox_expected.bin").write_bytes(raw[::32].tobytes())
    (out/"sc.bin").write_bytes((probe/"sc.bin").read_bytes())

    def t(q,ext,loc,n,rows=1,external_stride=0,local_stride=0):
        return push(q,transfer("copy",q,DDR+ext,loc,n,rows,external_stride,local_stride).descriptor)

    def vc(pc,work,base,slot,outer=0):
        return push(4,pc | work<<9 | 0xffff<<18 | base<<34 | slot<<56 | outer<<60)

    rms_code=(rms/"vc.bin").read_bytes()
    cast_code,_=program("fast")
    cast_pc=len(rms_code)//4
    d=tc("QKV",1,64,GROUPS,dict(weight=[WEIGHT,WEIGHT+WINDOW],configuration=[CFG,CFG+GROUPS*192],
                                 b0_stride_lines=18,b1_stride_lines=18),TC_OUT).descriptor
    d=(d&~(((1<<22)-1)<<22)) | ACT<<22
    template=b"".join((t(0,0,B3,0x6000),t(0,0x6000,ACT,N*8),t(0,0x8000,CFG,GROUPS*192),
                       vc(0,64,VC,6),push(5,B3<<32 | 15<<64),t(0,PITCH,WEIGHT,WINDOW),
                       t(1,PITCH+1024,CFG,128,GROUPS,1152,192),push(3,d),
                       vc(cast_pc,tiles,TC_OUT,10,2),vc(cast_pc,tiles,TC_OUT+64,10,2),
                       t(2,OUTPUT,TC_OUT,128,tiles,128,256)))
    code=link_text(npc_object)
    image=code.ljust(HEADER,b"\0")+template+struct.pack("<I",tiles)
    image=image.ljust((len(image)+63)//64*64,b"\0")
    (out/"npc.bin").write_bytes(image)
    (out/"vc.bin").write_bytes(rms_code+cast_code)
    facts=dict(geometry="0.8B W4 full Layer 0 QKV, online RMS/G64 and 40 B fast conversion",
               ld0=3+tiles,ld1=tiles,st=1,tc=tiles,vc=3,sc=1,output_offset=OUTPUT,
               bytes=len(fp),tcm_bytes=len(image),npc_code_bytes=len(code),cast_code_bytes=len(cast_code),
               bound_min_s32=lo,bound_max_s32=hi,golden_sha256=hashlib.sha256(fp).hexdigest())
    (out/"case.json").write_text(json.dumps(facts,indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("c31","probe","npc_object","lib_path","out"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    bind(**vars(args))


if __name__=="__main__":
    main()
