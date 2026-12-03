"""Create full Qwen3.5 L0 QKV TC and SC replay vectors from C26/C28 artifacts."""
import argparse
import ctypes as ct
import hashlib
import json
import mmap
import struct
from pathlib import Path

import numpy as np

from tools.gen2_pack import FORMATS, native_panels, pack, unpack

QKV="model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
CONFIG=0x0C6000
ACT=0x0C0000
WEIGHT0=0x080000
WEIGHT1=0x100000
OUT=0x1E0040
BASES=(CONFIG,ACT,WEIGHT0,WEIGHT1,OUT)


def ptr(a):
    return a.ctypes.data


def setup(lib,ref):
    c=ct.CDLL(str(lib))
    c.c29_activation.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_uint]
    c.c29_activation.restype=ct.c_uint16
    c.c29_partial.argtypes=[ct.c_void_p]*4+[ct.c_uint16,ct.c_uint,ct.c_uint,ct.c_void_p]
    c.c29_partial.restype=ct.c_uint
    c.c29_reduce.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_uint,ct.c_void_p]
    c.c29_reduce.restype=None
    r=ct.CDLL(str(ref))
    r.c26_project.argtypes=[ct.c_void_p]*3+[ct.c_uint]*4+[ct.c_void_p]*2
    r.c26_project.restype=None
    return c,r


def desc(fmt,n,m=1,fold=2):
    out=sum(base<<(i*22) for i,base in enumerate(BASES))
    wire=FORMATS[fmt]
    out|=m<<110
    out|=(fold-1)<<115
    out|=(n.bit_length()-6)<<116
    out|=(wire|(wire<<3))<<118
    out|=(10 if fmt==2 else 0)<<124
    out|=254<<130  # signed ref_exp -2, Q16 units
    return out.to_bytes(32,"little")


def packet(c,fmt,codes,scales,zeros,a8,aq):
    n=len(a8)
    parts=np.empty(192,np.uint8)
    clipped=c.c29_partial(ptr(codes),ptr(scales),ptr(zeros),ptr(a8),aq,fmt,n,ptr(parts))
    data=desc(fmt,n)+pack(zeros,4).tobytes().ljust(64,b"\0")+scales.tobytes()
    data+=struct.pack("<H",aq).ljust(64,b"\0")
    a=np.zeros((n//8,64),np.int8)
    a[:,:8]=a8.reshape(-1,8)
    data+=a.tobytes()
    planes=unpack(codes,8 if fmt==0 else 4)
    for j in (0,16):
        data+=native_panels(planes[j:j+16],fmt,n,2,1).tobytes()
    return data+parts.tobytes(),parts,clipped


def i48(raw):
    a=np.frombuffer(raw,np.uint8).reshape(-1,6).astype(np.int64)
    v=a @ (np.int64(1) << np.arange(0,48,8,dtype=np.int64))
    return (v^(1<<47))-(1<<47)


def project(a,c,r,fmt):
    stem=f"f{fmt}"
    model=a.c26/"models"/"2B"/stem
    meta=json.loads(model.with_suffix(".json").read_text())
    rec=meta["matrices"][QKV]
    oc,k,g=rec["rows"],rec["columns"],rec["group"]
    assert oc==6144 and k==2048 and g==(64 if fmt==1 else 32)
    tiles,groups=oc//32,k//g
    with np.load(a.c28/"decode"/"gold"/"2B"/stem/"L0.npz") as z:
        x=np.ascontiguousarray(z["normalized"],dtype=np.float32)
        frozen=np.ascontiguousarray(z["conv"][:,-1],dtype=np.float32)
    file=model.with_suffix(".vpack").open("rb")
    image=mmap.mmap(file.fileno(),0,access=mmap.ACCESS_COPY)
    ball=np.ndarray((groups,oc,g//2),np.uint8,buffer=image,offset=rec["packed"])
    sall=np.ndarray((groups,oc),"<u2" if fmt==1 else np.uint8,buffer=image,offset=rec["scale"])
    zall=np.ndarray((groups,oc),np.uint8,buffer=image,offset=rec["zero"]) if fmt==1 else np.zeros((groups,oc),np.uint8)
    gold=np.empty_like(frozen)
    r.c26_project(ptr(ball),ptr(sall),ptr(zall) if fmt==1 else None,oc,k,fmt,g,ptr(x),ptr(gold))
    if frozen.tobytes()!=gold.tobytes():
        raise RuntimeError("recomputed projection differs from archived C28 golden")
    a8=np.empty((groups,g),np.int8)
    aq=[c.c29_activation(ptr(x[j*g:(j+1)*g]),ptr(a8[j]),g) for j in range(groups)]
    clipped=0
    result=np.empty_like(frozen)
    peak=0
    pack_file=a.scratch/f"tc-{stem}.raw"
    with pack_file.open("wb") as tb,(a.out/f"qkv-{stem}-s48.bin").open("wb") as sb:
        tb.write(struct.pack("<4sI",b"TC29",groups*tiles))
        for t in range(tiles):
            p=np.empty((groups,192),np.uint8)
            for j in range(groups):
                cols=slice(t*32,(t+1)*32)
                wire,p[j],clamp=packet(c,fmt,ball[j,cols],sall[j,cols].astype("<u2"),zall[j,cols],a8[j],aq[j])
                clipped+=clamp
                tb.write(wire)
            sb.write(p.tobytes())
            c.c29_reduce(ptr(p),None,groups,ptr(result[t*32:(t+1)*32]))
            peak=max(peak,int(np.max(np.abs(i48(p.tobytes())))))
    if clipped:
        raise RuntimeError("real projection encountered a term clamp requiring explicit metadata")
    if frozen.tobytes()!=result.tobytes():
        raise RuntimeError(f"reduced bytes differ from C28 golden ({np.sum(frozen!=result)} elements)")
    (a.out/f"qkv-{stem}-golden.fp32").write_bytes(frozen.tobytes())
    (a.out/f"qkv-{stem}-activation.fp32").write_bytes(x.tobytes())
    (a.out/f"qkv-{stem}-a8.bin").write_bytes(a8.tobytes())
    (a.out/f"qkv-{stem}-activation-fp16.bin").write_bytes(np.asarray(aq,dtype="<u2").tobytes())
    return dict(fmt=fmt,n=oc,k=k,group=g,m=1,fold=2,tiles=tiles,groups=groups,tc_jobs=tiles*groups,
                clip_terms=clipped,peak_s48_term=peak,golden_bytes=gold.nbytes,byte_differences=0,
                golden_sha256=hashlib.sha256(gold.tobytes()).hexdigest(),
                activation_sha256=hashlib.sha256(x.tobytes()).hexdigest())


def synthetic(a,c):
    rng=np.random.default_rng(35929)
    n=128
    act=rng.integers(-128,128,n,dtype=np.int8)
    codes=rng.integers(0,256,(32,n),dtype=np.uint8)
    scales=np.full(32,0x2400,dtype="<u2")
    zeros=np.zeros(32,np.uint8)
    data,_,clip=packet(c,0,codes,scales,zeros,act,0x2C00)
    assert clip==0
    (a.scratch/"tc-int8-g128.raw").write_bytes(struct.pack("<4sI",b"TC29",1)+data)
    (a.out/"tc-int8-g128-single.input").write_bytes(struct.pack("<4sI",b"TC29",1)+data)
    assert len(data)==32+192+(n//8+n//2)*64+192


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for opt in ("c26","c28","lib","c26_lib","scratch","out"):
        p.add_argument(opt,type=Path)
    a=p.parse_args()
    c,r=setup(a.lib,a.c26_lib)
    a.out.mkdir(parents=True,exist_ok=True)
    synthetic(a,c)
    results=[project(a,c,r,fmt) for fmt in (1,2)]
    print(json.dumps(results,indent=2))
    (a.out/"qkv-real.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
