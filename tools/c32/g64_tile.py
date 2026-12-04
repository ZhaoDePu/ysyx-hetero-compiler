
"""True L0 activation: Wave2 RMSNorm -> SC exact G64 -> dense grouped TC."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from firmware.gen2_npc.build import link_text
from tools.c27.waits import Access, Command, encode_firmware
from tools.c28.plan import make_image
from tools.c30.schedule import tc, transfer
from tools.c31.layers import ROOT, macro
from tools.vc_asm import assemble

DDR=0x800000000
B3=0x180000
ACT=B3+0x10000
CFG=B3+0x20000
VC=B3+0x1000
WEIGHT=0x80000
TC_OUT=0x100000
OUTPUT=0x1000000
N=1024
GROUPS=16
WINDOW=1152*GROUPS


def make(c31,out,gpu,npc,clib,wave2_capture=None):
    rms=c31/"layer-stages"/"l0-rms"
    pack=c31/"models"/"0.8B-f1-gen21.bin"
    mapping=json.loads(pack.with_suffix(".json").read_bytes())
    kind="RMSNorm" if wave2_capture is None else "SwiGLU"
    tensor="model.language_model.layers.0."
    tensor+= "linear_attn.in_proj_qkv.weight" if wave2_capture is None else "mlp.down_proj.weight"
    m=mapping["matrices"][tensor]
    n,groups=m["cols"],m["groups"]
    window=1152*groups
    if m["group"]!=64 or n!=64*groups or window>65536:
        raise ValueError("invalid one-tile weight geometry")
    init=bytearray(0x40000)
    shift=6 if wave2_capture is None else 8
    slot_size=(1<<shift)*64
    input_area=(VC-B3)+slot_size*(5 if wave2_capture is None else 3)
    if input_area>ACT-B3:
        raise ValueError("front-end reaches live A panels")
    header=struct.pack("<IIII",groups,VC+2*slot_size-B3,ACT-B3,CFG+128-B3)
    init[32:32+len(header)]=header
    if wave2_capture is None:
        pos=0
        for rec in (rms/"input.hex").read_text().splitlines():
            if rec.startswith("@"):
                pos=int(rec[1:],16)
            else:
                slot,line=divmod(pos,256)
                at=(VC-B3)+slot_size*slot+64*line
                init[at:at+64]=bytes.fromhex(rec)[::-1]
                pos+=1
        micro=(rms/"vc.bin").read_bytes()
        normalized=np.fromfile(rms/"vc-oracle-slot2.bin","<f4")
    else:
        with np.load(wave2_capture) as captured:
            for slot,label in enumerate(("swiglu_gate","swiglu_up")):
                at=VC-B3+slot*slot_size
                init[at:at+n*4]=captured[label].astype("<f4").tobytes()
            normalized=np.ascontiguousarray(captured["swiglu_product"],dtype="<f4")
        micro,_=assemble(macro(ROOT/"firmware/gen2_npc/vc_wave2b.vcs","swiglu",True))
    with pack.open("rb") as f:
        f.seek(m["offset"])
        weight=f.read(window)
    assert len(weight)==window
    init[0x30000:0x30000+window]=weight
    for k in range(groups):
        row=weight[k*1152+1024:(k+1)*1152]
        at=CFG-B3+192*k
        init[at:at+128]=row

    lib=ct.CDLL(str(clib))
    p=ct.c_void_p
    packfn=lib.c29_activation
    packfn.argtypes=[p,p,ct.c_uint]
    packfn.restype=ct.c_uint16
    pfn=lib.c32_native_w4_raw
    pfn.argtypes=[p,ct.c_uint,ct.c_uint,ct.c_uint,p,p]
    pfn.restype=None
    gold=np.empty(32,dtype="<i4")
    pfn(ct.create_string_buffer(weight),32,n,64,normalized.ctypes.data,gold.ctypes.data)
    act,config=bytearray(n*8),bytearray(init[CFG-B3:CFG-B3+groups*192])
    for j in range(groups):
        a8=np.empty(64,np.int8)
        half=packfn(normalized[64*j:].ctypes.data,a8.ctypes.data,64)
        for line in range(8):
            at=(j*8+line)*64
            act[at:at+8]=a8[8*line:8*(line+1)].tobytes()
        config[j*192+128:j*192+132]=struct.pack("<I",half)

    commands,descs=[],[]
    def add(name,queue,d,*a):
        commands.append(Command(name,queue,a))
        descs.append(d)
    def move(name,q,offset,sram,count):
        obj=transfer(name,q,DDR+offset,sram,count)
        commands.append(obj.cmd)
        descs.append(obj.descriptor)
    def read(at,n):
        return Access("sram",at,n)
    def write(at,n):
        return Access("sram",at,n,True)
    move("rms-parameters-and-input",0,0,B3,input_area)
    move("zero-inactive-A-lanes",0,ACT-B3,ACT,n*8)
    move("static-config",0,CFG-B3,CFG,groups*192)
    move("real-W4-weight-window",1,0x30000,WEIGHT,window)
    d=(n//16)<<9 | 0xffff<<18 | VC<<34 | shift<<56
    ports=[read(VC,2*slot_size),write(VC+2*slot_size,n*4)]
    if wave2_capture is None:
        ports.append(read(VC+3*slot_size,2*slot_size))
    add("online-"+kind,4,d,*ports)
    d=B3<<32 | 15<<64
    add("online-g64-a8",5,d,read(B3,64),read(VC+2*slot_size,n*4),write(ACT,n*8),write(CFG,groups*192))
    # TC descriptor from the native projection builder with both live
    # activation and config bases rebound to the exact SC output addresses.
    home=dict(weight=[WEIGHT,WEIGHT+WINDOW],configuration=[CFG,CFG+groups*192],
              b0_stride_lines=18,b1_stride_lines=18)
    k=tc("dense-w4",1,64,groups,home,TC_OUT).descriptor
    k=(k&~(((1<<22)-1)<<22))|ACT<<22
    add("consume-live-g64",3,k,read(ACT,n*8),read(CFG,groups*192),read(WEIGHT,window),write(TC_OUT,128))
    move("store-qkv",2,OUTPUT,TC_OUT,128)
    move("store-audit-a-panels",2,OUTPUT+128,ACT,n*8)
    move("store-audit-config",2,OUTPUT+128+n*8,CFG,groups*192)
    firmware=make_image(link_text(npc),encode_firmware(commands,descs))
    assert len(firmware)%64==0
    body=gold.tobytes()+bytes(act)+bytes(config)
    out.mkdir(parents=True,exist_ok=False)
    for name,data in (("ddr_init.bin",init),("ddr_expected.bin",body),("mailbox_expected.bin",gold.tobytes()[:4]),
                      ("npc.bin",firmware),("vc.bin",micro),("sc.bin",gpu.read_bytes())):
        (out/name).write_bytes(data)
    meta=dict(geometry=f"real Qwen3.5-0.8B W4 Layer 0 {kind} -> G64 -> first 32 projection outputs",
              projection_columns=32,active_words=n,group_size=64,out_bytes=len(body),
              output_offset=OUTPUT,tc=1,sc=1,vc=1,ld0=3,ld1=1,st=3,
              s32_min=int(gold.min()),s32_max=int(gold.max()),
              golden_sha256=hashlib.sha256(body).hexdigest(),retains_unmodified_static_scale_config=True)
    (out/"case.json").write_text(json.dumps(meta,indent=2)+"\n")
    (out/"footprints.json").write_text(json.dumps([dict(name=x.name,queue=x.queue,
                                                       rows=[vars(y) for y in x.accesses]) for x in commands],indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("c31","out","gpu","npc","clib"):
        p.add_argument(arg,type=Path)
    p.add_argument("--wave2-capture",type=Path)
    a=p.parse_args()
    make(**vars(a))


if __name__=="__main__":
    main()
