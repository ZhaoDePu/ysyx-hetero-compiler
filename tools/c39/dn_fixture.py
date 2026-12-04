"""Create nonzero-DeltaNet microbench inputs and an independent Wave2-C99 oracle."""
import argparse
import ctypes as ct
from pathlib import Path

import numpy as np


def write(path, values):
    path.write_text("".join(f"{word:08x}\n" for word in values),encoding="ascii")


def generate(wave, rom):
    rng=np.random.default_rng(39)

    def floats(shape):
        return (rng.integers(-127,128,size=shape,dtype=np.int16).astype(np.float32)*np.float32(1/512))

    def raw(x):
        return np.ascontiguousarray(x,dtype="<f4").reshape(-1).view("<u4")

    prior,q,k,v=(floats((128,128)),floats(128),floats(128),floats(128))
    prior[0,:8]=[0.0,-0.0,1e-40,-1e-40,0.5,-0.5,1.0,-1.0]
    v[10]=np.float32(-0.0)
    a,b=raw([0.75]),raw([0.125])
    inputs=[raw(prior),raw(q),raw(k),raw(v),a,b]
    state=np.empty(128*128,dtype="<u4")
    output=np.empty(128,dtype="<u4")
    fn=ct.CDLL(str(wave)).c32_dn_heads
    fn.argtypes=[ct.c_void_p]*6+[ct.c_uint]+[ct.c_void_p]*2
    fn.restype=None
    fn(*(x.ctypes.data for x in inputs),1,state.ctypes.data,output.ctypes.data)
    write(Path(str(rom)+".dn-in"),np.concatenate(inputs))
    write(Path(str(rom)+".dn-gold"),np.concatenate((state,output)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wave",type=Path)
    parser.add_argument("rom",type=Path)
    args=parser.parse_args()
    generate(args.wave,args.rom)
