"""Independent zero-score PV checks, including INT8 block boundaries."""
import argparse
import ctypes as ct
from pathlib import Path

import numpy as np
from tools.c24.attention import table

D, HEADS = 128, 12
I32 = np.dtype("<i4")

def rounded(x):
    return np.copysign(np.floor(np.abs(x) + .5), x).astype(I32)

def fixture(n, rng):
    code = rng.integers(-127, 128, (n, 2, D), dtype=np.int16).astype(np.int8)
    scale = rng.integers(1, 9000, (n, 2), dtype=np.int64)
    cache = np.zeros((n, 4, 132), np.uint8)
    cache[:, 2:, :D] = code.view(np.uint8)
    cache[:, 2:, D:] = np.ascontiguousarray(scale.astype("<u4")).view(np.uint8).reshape(n, 2, 4)
    return code, scale, cache

def reference(code, scale, block):
    if not block:
        return rounded((code * scale[:,:,None]).sum(axis=0, dtype=np.int64) / len(code))
    mix = np.zeros((2, D), np.float64)
    for start in range(0,len(code),block):
        s = scale[start:start+block]
        c = code[start:start+block].astype(np.int64)
        peak = s.max(axis=0)
        q = (s * 127 + peak // 2) // peak
        mix += (q[:,:,None] * c).sum(axis=0) * (peak[:,None] / (127*len(code)))
    return rounded(mix)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    model = ct.CDLL(str(args.library))
    fn = model.c24_gqa_width
    fn.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_uint,ct.c_uint,ct.c_uint,ct.c_void_p,ct.c_void_p,ct.c_uint]
    fn.restype = ct.c_int
    query = np.zeros((HEADS,D), I32)
    out = np.empty_like(query)
    exp = np.rint(np.exp(-np.arange(4097)/256) * (1<<24)).astype("<u4")
    rng = np.random.default_rng(2406)
    rows = []
    for n in (1,127,128,129,480,481,2048,8192):
        code, scale, cache = fixture(n, rng)
        for block in (0,128,8192):
            assert not fn(query.ctypes.data,cache.ctypes.data,n,HEADS,D,exp.ctypes.data,out.ctypes.data,block)
            gold = np.repeat(reference(code,scale,block),6,axis=0)
            np.testing.assert_array_equal(out,gold)
            rows.append(dict(context=n,block=block,output_elements=out.size,result="exact"))
    # Algebraic oracle for the rejection sampler, including q with truncated support.
    p = np.array([.2,.6,.1,.1])
    for q in (np.array([.5,.2,.3,0]), np.array([.9,.1,0,0])):
        accepted = np.minimum(p,q)
        tail = np.maximum(p-q,0)
        np.testing.assert_allclose(accepted + (1-accepted.sum())*tail/tail.sum(),p)
    table(args.out,rows)

if __name__ == "__main__":
    main()
