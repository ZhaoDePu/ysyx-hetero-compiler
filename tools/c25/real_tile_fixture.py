"""Create a Stage 0 dual-TC actual-weight test from the marshaled LM head tiles."""
import argparse
import json
from pathlib import Path
import numpy as np
from tools.gen2_pack import decoded, unpack
from tools.c25.tc_vectors import words


def make(path):
    m=json.loads((path/"format.json").read_text())
    fmt,g,f,rows=(m[k] for k in ("sdk_format","group","folded_lines","logical_rows"))
    n=m["panel_count"]
    native=np.fromfile(path/"panels.bin",np.uint8).reshape(n,f,64)
    symbols=unpack(native[:,:,:32].reshape(g//4,32),4).reshape(g//4,16,4).transpose(1,0,2).reshape(16,g)
    zp=unpack(np.fromfile(path/"zeros.bin",np.uint8),4)
    codes=decoded(symbols,fmt,zp[:,None])
    raw=np.fromfile(path/"scales.bin",dtype="<u2")
    w=raw.view("<f2").astype(np.float64) if fmt==1 else np.exp2(raw.astype(np.int32)-128)
    inputs=((np.arange(rows*g,dtype=np.int32).reshape(rows,g)*3+19)%41-20).astype(np.int8)
    value=(inputs.astype(np.int64)@codes.astype(np.int64).T)*w*(1<<16)
    expected=(np.sign(value)*np.floor(np.abs(value)+.5)).astype("<i8")
    panel=np.zeros((n,64),np.uint8)
    for i in range(n):
        for j in range(rows):
            panel[i,j*f*4:(j+1)*f*4]=inputs[j,i*f*4:(i+1)*f*4].view(np.uint8)
    words(path/"a.hex",panel)
    data=np.zeros((n,128),np.uint8)
    data[:,:64*f]=native.reshape(n,64*f)
    for slot in (0,1):
        words(path/f"b{slot}.hex",data)
    words(path/"scale.hex",np.tile(raw,2).astype("<u2").view(np.uint8).reshape(1,64))
    words(path/"expected.hex",np.tile(expected,(1,2)).view(np.uint8).reshape(rows,256))
    zp64=int.from_bytes((path/"zeros.bin").read_bytes(),"little")
    (path/"metadata.txt").write_text(f"{m['wire_format']} {f} {rows} {g} 0 {zp64:016x} {m['scale_code']} -2\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tile",type=Path)
    make(p.parse_args().tile)
