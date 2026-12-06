"""Create signed-P5 component tests on real MTP FC/Transformer/head weights."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import struct

import numpy as np

from tools.c32.model import ptr
from tools.c43.abi import Descriptor, HEADER, NULL, TENSOR, WIRE
from tools.c48a.pack import WIDTHS


def export(path, body, width=4):
    if len(body)%width:
        raise ValueError("unaligned fixture")
    with path.open("w") as f:
        for lo in range(0,len(body),65536):
            data=body[lo:lo+65536]
            f.write("".join(data[x:x+width][::-1].hex()+"\n" for x in range(0,len(data),width)))


def quant(values, lib):
    n=values.size//64
    lib.gen3_quant64.argtypes=[ct.c_void_p]*3
    lib.gen3_quant64.restype=ct.c_int
    a=np.empty((n,64),np.int8)
    scale=np.zeros(-(-n//32)*32,"<u2")
    for g in range(n):
        assert not lib.gen3_quant64(ptr(values[64*g:]),ptr(a[g]),ptr(scale[g:]))
    return a.tobytes()+scale.tobytes()


def program(n,k,head):
    op=Descriptor(5 if head else 1,0,255,0,1,0,0x20 if head else 0,0,0,
                  n,k,0,NULL,1280,0,15360 if head else 256,0xffff)
    barrier=Descriptor(6,0,255,0,1,1,0,0,0,0,0,NULL,NULL,15360 if head else 0,0,0,0xffff)
    header=HEADER.pack(0x00030002434d3347,2,1,64,128,0,0,1,1,0,0,0,0,0,0)
    return header+WIRE.pack(*op.words())+WIRE.pack(*barrier.words())+TENSOR.pack(0,0,n,k)


def windows(dir,inputs):
    offsets=[]
    cursor=0
    lines=[]
    with (dir/"read-beats.hex").open("w") as f:
        for addr,data in inputs:
            assert not addr%64
            data=data.ljust((len(data)+63)&-64,b"\0")
            lines.append(f"{addr:016x}{len(data):08x}{cursor:08x}\n")
            cursor+=len(data)//16
            for lo in range(0,len(data),65536):
                chunk=data[lo:lo+65536]
                f.write("".join(chunk[x:x+16][::-1].hex()+"\n" for x in range(0,len(chunk),16)))
    (dir/"read-ranges.hex").write_text("".join(lines))
    return cursor


def emit(dir,lib,tcm,weight,metadata,values,raw,head,high):
    dir.mkdir()
    n,k=raw.size,values.size
    baked=program(n,k,head)
    (dir/"case.g3mc.bin").write_bytes(baked)
    export(dir/"tcm.hex",baked.ljust(0x3280,b"\0")+tcm[0x3280:])
    a8=quant(values,lib)
    export(dir/"a8.hex",a8)
    base=0x800000000 if high else 0x40000000
    bases=(base,base+0x3000000,*(base+0x3100000+i*0x100000 for i in range(5)))
    (dir/"bases.hex").write_text("".join(f"{x:016x}\n" for x in bases))
    read=windows(dir,((bases[0],weight),(bases[1],metadata)))
    # Host prestages only engine A8 codes and scales in this component test.
    output=bytes(4) if head else (raw.astype(np.float32)*np.float32(2**-16)).tobytes()
    export(dir/"input.hex",bytes(len(output)))
    export(dir/"hidden.hex",output)
    best=int(raw.argmax()) if head else 0
    score=int(raw[best]) & 0xffffffff if head else 0
    if head:
        export(dir/"logits.hex",raw.tobytes())
        export(dir/"slots.hex",struct.pack("<4I",best,score,0xffffffff,0))
    fields=(2,read,0,1,len(output)//4,0,0,0,0,int(head),best,score,0,1)
    (dir/"case.hex").write_text("".join(f"{x:08x}\n" for x in fields))
    (dir/"audit.hex").write_text("".join(f"{x:08x}\n" for x in (101 if head else 100,n,len(a8)//4)))
    return dict(n=n,k=k,weight=len(weight),metadata=len(metadata),word_count=raw.size,
                local_top1=best if head else None,physical_base=hex(base))


def run(a):
    info=json.loads((a.pack/"image.json").read_bytes())
    lib=ct.CDLL(str(a.lib))
    tcm=a.tcm.read_bytes()
    assert len(tcm)==16384
    a.out.mkdir()
    results={}
    with (a.pack/"body.w4").open("rb") as w,(a.pack/"body.meta").open("rb") as meta:
        for tensor,r in info["body"].items():
            if "meta_offset" not in r:
                continue
            key=tensor.removeprefix("mtp.").removesuffix(".weight")
            w.seek(r["weight_offset"]);meta.seek(r["meta_offset"])
            values=np.fromfile(a.trace/f"{key}_input.f32.bin","<f4")
            raw=np.fromfile(a.trace/f"{key}_out.q16.bin","<i4")
            results[key]=emit(a.out/key,lib,tcm,w.read(r["payload_bytes"]),meta.read(r["metadata_bytes"]),
                              values,raw,False,a.high)
    values=np.fromfile(a.trace/"final_draft_hidden.bin","<f4")
    for count in WIDTHS[:-1]:
        name=f"head-{count}"
        sub=a.pack/str(count)
        raw=np.fromfile(a.trace/f"head_{count}.q16.bin","<i4")
        row=emit(a.out/name,lib,tcm,(sub/"head.w4").read_bytes(),(sub/"head.meta").read_bytes(),
                 values,raw,True,a.high)
        row["global_top1"]=int(np.fromfile(sub/"global-id.u32","<u4")[row["local_top1"]])
        results[name]=row
    (a.out/"cases.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("lib","tcm","pack","trace","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--high",action="store_true")
    run(p.parse_args())
