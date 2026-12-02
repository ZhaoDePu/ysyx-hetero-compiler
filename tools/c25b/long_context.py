"""C24 RNG and frozen token corpus, plus real official Layer-0 K/V snapshots."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import random

import numpy as np
from tools.c24.attention import table
from tools.c24.check import fixture
from tools.c25.model_pack import Weights
from tools.c11_qwen_export import fp32
from tools.c25b.pv import quantized_block
from tools.c25b.tc_vectors import fixture as tc_fixture


def operator(lib):
    fn = ct.CDLL(str(lib)).c25b_gqa_width
    fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_uint, ct.c_uint, ct.c_uint, ct.c_void_p,
                   ct.c_void_p, ct.c_uint]
    fn.restype = ct.c_int
    return fn


def compare(fn, cache, q, kind, n, exp):
    outputs = []
    for mode in range(4):
        out = np.empty_like(q)
        if fn(q.ctypes.data,cache.ctypes.data,n,*q.shape,exp.ctypes.data,out.ctypes.data,mode):
            raise ValueError("PV invocation rejected")
        outputs.append(out)
    rows = []
    for mode, out in enumerate(outputs):
        for ref, label in ((0, "c25-int-exact"),(1,"fp32-pv")):
            x, y = outputs[ref].astype(np.float64).ravel(), out.astype(np.float64).ravel()
            err = np.abs(x-y)
            cosine = (x @ y) / (np.linalg.norm(x) * np.linalg.norm(y))
            rows.append(dict(dataset=kind, context=n, mode=("base","fp32","bf16","u16-split")[mode],
                             reference=label, max_q16_lsb=int(err.max()), rmse_q16_lsb=np.sqrt(np.mean(err**2)),
                             max_abs=err.max()/65536, cosine=cosine, exact=int((err == 0).sum()),
                             elements=err.size))
    return rows


def c24_ids(a):
    old = np.loadtxt(a.ids, dtype=np.int64)
    if len(old) != 8192:
        raise ValueError("C24 archived prefix required")
    p = {x["name"]: x["ids"] for x in json.loads(a.prompts.read_text())}
    fillers = [p[x] for x in ("p1", "p2", "p3", "dry", "amphibian")]
    rng = random.Random(24)
    expanded = []
    while len(expanded) < 32768:
        expanded.extend(rng.choice(fillers))
    suffix = p["chairs"]
    for n in (2048,8192,32768):
        expanded[n-len(suffix):n] = suffix
    ids = np.asarray(expanded[:32768])
    np.testing.assert_array_equal(ids[:8192], old)
    return ids


def layer0(a, ids):
    model = Weights(a.checkpoint, a.shape)
    h, heads, dim = (1536, 12, 128) if a.shape == 15 else (896, 14, 64)
    gamma = model.weights("layers.0.input_layernorm.weight", (h,))
    weights = []
    for name, size in (("q", heads*dim), ("k", 2*dim), ("v", 2*dim)):
        stem = "layers.0.self_attn." + name + "_proj"
        weights.append((model.weights(stem+".weight", (size,h)), model.weights(stem+".bias", (size,))))
    emb = model.tensors.bf16("model.embed_tokens.weight", (151936,h))
    cache = np.empty((len(ids),4,dim+4), np.uint8)
    rotate = []
    theta = np.power(1e6, -np.arange(0,dim,2,dtype=np.float64)/dim)
    for first in range(0, len(ids), 512):
        end = min(len(ids),first+512)
        x = fp32(emb[ids[first:end]])
        x *= gamma / np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1e-6)
        k, v = (x @ w.T + b for w,b in weights[1:])
        phase = np.arange(first,end)[:,None,None] * theta
        c, s = np.cos(phase), np.sin(phase)
        lo, hi = np.split(k.reshape(-1,2,dim),2,axis=-1)
        k = np.concatenate((lo*c-hi*s, lo*s+hi*c),axis=-1)
        kv = np.rint(np.concatenate((k,v.reshape(-1,2,dim)),axis=1)*65536).astype(np.int64)
        scale = np.maximum(1,(np.max(np.abs(kv),axis=-1)+63)//127)
        magnitude = (np.abs(kv)+scale[:,:,None]//2)//scale[:,:,None]
        code = (np.sign(kv)*magnitude).clip(-127,127).astype(np.int8)
        cache[first:end,:,:dim] = code.view(np.uint8)
        cache[first:end,:,dim:] = scale.astype("<u4").view(np.uint8).reshape(-1,4,4)
        if end in (8192,32768):
            w,b = weights[0]
            q=(x[-1]@w.T+b).reshape(heads,dim)
            lo,hi=np.split(q,2,axis=-1)
            q=np.concatenate((lo*c[-1]-hi*s[-1],lo*s[-1]+hi*c[-1]),axis=-1)
            rotate.append(np.rint(q*65536).astype("<i4"))
    return cache,rotate


def native_fixture(path, cache, q, n, lut):
    dim = q.shape[-1]
    codes = cache[:n,0,:dim].view(np.int8).astype(np.int64)
    scale = np.frombuffer(cache[:n,0,dim:].tobytes(),"<u4").astype(np.int64)
    value_scale = np.frombuffer(cache[:n,2,dim:].tobytes(),"<u4").astype(np.int64)
    raw = (q[:4].astype(np.int64)@codes.T)*scale
    div = 741455 if dim==128 else 8*65536
    score = np.sign(raw)*((np.abs(raw)+div//2)//div)
    if dim==64:
        score = np.clip(score,-(1<<26),1<<26)
    first = 128*(int(score[0].argmax())//128)
    delta = score.max(axis=-1,keepdims=True) - score[:,first:first+128]
    masked = delta >= 16*65536
    delta = np.minimum(delta,16*65536-1)
    l = lut.astype(np.int64)
    idx, frac = delta//256, delta%256
    coeff = ((256-frac)*l[idx]+frac*l[idx+1]+128)//256
    coeff[masked] = 0
    gain = coeff*value_scale[first:first+128]
    q16, exponents = zip(*(quantized_block(row) for row in gain))
    tc_fixture(path,np.stack(q16),cache[first:first+128,2,:32].view(np.int8),2)
    (path/"provenance.json").write_text(json.dumps(
        dict(context=n, first=first, query_heads=[0,1,2,3], kv_head=0, value_channels=[0,31],
             gain_unit=list(exponents), source="official FP32 Layer 0 QKV, C24 context, KV8, frozen LUT"),
        indent=2)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint","prompts","ids","library","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--vectors",type=Path)
    p.add_argument("--shape", type=int,choices=(5,15),required=True)
    a=p.parse_args()
    fn=operator(a.library)
    exp = np.rint(np.exp(-np.arange(4097)/256) * (1<<24)).astype("<u4")
    rows=[]
    if a.shape==15:
        rng=np.random.default_rng(2406)
        for n in (1,127,128,129,480,481,2048,8192,32768):
            _,_,kv=fixture(n,rng)
            if n>=8192:
                rows.extend(compare(fn, kv, np.zeros((12,128),"<i4"), "c24-uniform-p-stress", n, exp))
    cache, qs=layer0(a,c24_ids(a))
    for n,q in zip((8192,32768),qs):
        rows.extend(compare(fn, cache, q, f"official-q{a.shape}-layer0-fp32-projections-kv8",n,exp))
        if a.vectors:
            native_fixture(a.vectors/f"real-q{a.shape}-{n}",cache,q,n,exp)
    table(a.out,rows)


if __name__=="__main__":
    main()
