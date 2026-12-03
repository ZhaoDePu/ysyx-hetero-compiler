"""Bounded 2B W4 stream replay and explicit accounting for frozen B0/B1."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import time

import numpy as np

from tools.c11_qwen_export import sha256
from tools.c26.reference import Model, State, Weight, PREFIX
from tools.c28.decode_gold import checked, digest, state_bytes
from tools.c29.weights import align

POOL=1449551462    # floor(1.35 * 2**30)
WORK=128 * 2**20
BLOCK=65536


def target_only(original,dest):
    meta=json.loads(original.with_suffix(".json").read_bytes())
    if meta["format"]!=1:
        raise ValueError("W4+zp source required")
    if sha256(original)!=meta["sha256"]:
        raise ValueError("C26 source hash mismatch")
    matrices={k:v for k,v in meta["matrices"].items() if not k.startswith("mtp.")}
    extras={k:v for k,v in meta["extras"].items() if not k.startswith("mtp.")}
    n=align(max(max(m["end"] for m in matrices.values()),max(x["end"] for x in extras.values())))
    draft_starts=[m["packed"] for k,m in meta["matrices"].items() if k.startswith("mtp.")]
    draft_starts += [m["offset"] for k,m in meta["extras"].items() if k.startswith("mtp.")]
    if n>min(draft_starts):
        raise ValueError("C26 target ranges not prefix-contiguous")
    with original.open("rb") as source,dest.with_suffix(".part").open("wb") as f:
        for left in range(n,0,-2**20):
            want=min(left,2**20)
            src=source.read(want)
            if len(src)!=want:
                raise EOFError("short source")
            f.write(src)
    dest.with_suffix(".part").replace(dest)
    meta.update(matrices=matrices,extras=extras,bytes=n,sha256=sha256(dest),
                payload={"text":n,"mtp":0},source_sha256=meta["sha256"])
    dest.with_suffix(".json").write_text(json.dumps(meta,indent=2)+"\n")
    return meta


def pool(meta,context):
    dn=18*(16*128*128*4+6144*3*4)
    arenas=[("compact_text",meta["bytes"]),("committed_and_shadow",2*dn),("kv8",6*(context+2)*1088),
            ("ping_expanded",BLOCK),("pong_expanded",BLOCK),("work",WORK),("guard",4096)]
    cursor=0
    placements={}
    for name,n in arenas:
        at=align(cursor,4096)
        placements[name]=[at,at+n]
        cursor=at+n
    return dict(context=context,peak_bytes=cursor,margin_bytes=POOL-cursor,pool_limit=POOL,regions=placements)


class FirstLayerModel(Model):
    def layer(self,key,*args,**kwargs):
        out=super().layer(key,*args,**kwargs)
        if key==f"{PREFIX}layers.0.":
            self.l0=out.copy()
        return out


class StreamWeight(Weight):
    def __init__(self,source,image,library):
        super().__init__(source,image,library)
        self.lib.c29_project_stream_w4.argtypes=[ct.c_void_p]*3+[ct.c_uint]*2+[ct.c_void_p]*2
        self.lib.c29_project_stream_w4.restype=None
        self.transfer=[]

    def project(self,key,x):
        wp,sp,zp,rows,cols,fmt,g=self.matrix(key)
        if fmt!=1 or g!=64 or not zp:
            raise ValueError("expected frozen W4+zp/G64")
        x=np.ascontiguousarray(x,dtype=np.float32)
        y=np.empty(rows,dtype=np.float32)
        t=time.perf_counter_ns()
        self.lib.c29_project_stream_w4(wp,sp,zp,rows,cols,x.ctypes.data,y.ctypes.data)
        self.transfer.append(dict(tensor=key,compact_codes=rows*cols//2,scale_zp=3*rows*cols//g,
                                  native_B=align(rows,32)*cols,cpu_ns=time.perf_counter_ns()-t))
        return y


def fixture(weight,out):
    name="model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
    rec=weight.meta["matrices"][name]
    p=np.ndarray((rec["columns"]//64,rec["rows"],32),"u1",weight.mem,rec["packed"])
    # 32 output columns, split into two independent frozen TC B lanes.
    # Measure with real asymmetric source bytes and preserve lane ordering.
    dense=p[4,32:64].reshape(2,16,16,2).transpose(0,2,1,3).copy()
    if np.array_equal(dense[0],dense[1]):
        raise AssertionError("B0 and B1 must use distinct weight bytes")
    n=dense.nbytes//32
    src=dense.tobytes()
    dst=ct.create_string_buffer(n*64)
    ref=np.zeros((n,64),dtype=np.uint8)
    ref[:,:32]=dense.reshape(n,32)
    func=weight.lib.c29_expand_lines
    func.argtypes=[ct.c_char_p,ct.c_void_p,ct.c_size_t]; func.restype=None
    func(src,dst,n)
    assert dst.raw==ref.tobytes()
    # Aggregate 32 KiB dense (64 KiB native) per call, in cache.
    src*=32
    n*=32
    dst=ct.create_string_buffer(n*64)
    iterations=4000
    start=time.perf_counter_ns()
    for _ in range(iterations):
        func(src,dst,n)
    elapsed=time.perf_counter_ns()-start
    (out/"real-qkv-dense-b0b1.bin").write_bytes(src)
    (out/"real-qkv-native-b0b1.bin").write_bytes(dst.raw)
    return dict(calls=iterations,time_ns=elapsed,dense_B=len(src),native_B=len(dst.raw),
                measured_x86_cached_GBps=(len(src)+len(dst.raw))*iterations/elapsed,exact=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("source","image","math_lib","out"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    dest=a.out/"2B-w4-target.vpack"
    meta=target_only(a.image,dest)
    pools=[pool(meta,i) for i in (128,2048)]
    if not all(p["margin_bytes"]>=0 for p in pools):
        raise ValueError("compact state arena exceeded 1.35 GiB")
    w=StreamWeight(a.source,dest,a.math_lib)
    model=FirstLayerModel(w); other=FirstLayerModel(Weight(a.source,a.image,a.math_lib))
    online=State(); oracle=State()
    outcome=[]
    for token in (248045,872):
        at={}
        got,logits=model.step(token,online,capture=at)
        want,expected=other.step(token,oracle)
        checked(model.l0,other.l0);checked(got,want);checked(logits,expected)
        if state_bytes(online)!=state_bytes(oracle):
            raise AssertionError("2B compact stream state mismatch")
        census={key:sum(row[key] for row in w.transfer) for key in ("compact_codes","scale_zp","native_B","cpu_ns")}
        outcome.append(dict(token=token,top1=int(np.argmax(logits)),L0_hidden_sha256=digest(model.l0),hidden_sha256=digest(got),
                            logits_sha256=digest(logits),addresses=census,state_sha=state_bytes(online),
                            projection_ledger=w.transfer))
        w.transfer=[]
    stats=dict(pool=pools,steps=outcome,expand_fixture=fixture(w,a.out),compact_sha256=meta["sha256"],
               evidence="real C26 checkpoint, CPU byte-exact replay for L0 and full step; no physical A53/HP counters")
    (a.out/"stream-metrics.json").write_text(json.dumps(stats,indent=2)+"\n")
    print("C29_2B_STREAM_PASS",pools[-1]["peak_bytes"],flush=True)


if __name__=="__main__":
    main()
