"""Portable TC vectors plus packed Stage 0 stream fixtures."""
import argparse
from pathlib import Path
import struct
import numpy as np

from tools.gen2_pack import FORMATS, BITS, decoded, native_panels, pack


def words(path,a):
    path.write_text("".join(bytes(row)[::-1].hex()+"\n" for row in a))


def create(out):
    out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(2501)
    # 5 formats × 2 folds. G32 pairs remain within one physical scale group.
    for fmt,wire in enumerate(FORMATS):
        for fold in (1,2):
            g,m=32,4
            z=np.arange(16,dtype=np.uint8) if fmt==1 else np.zeros(16,dtype=np.uint8)
            a=rng.integers(-30,31,(m,g),dtype=np.int8)
            high=3 if fmt==4 else 1<<BITS[fmt]
            code=rng.integers(0,high,(2,16,g),dtype=np.uint8)
            native=np.stack([native_panels(c,fmt,g,fold,m) for c in code])
            w=decoded(code,fmt,z.reshape(1,16,1))
            gold=a.astype(np.int64)@w.astype(np.int64).transpose(0,2,1)
            area=out/f"fmt{fmt}-f{fold}"
            area.mkdir(exist_ok=True)
            # Compensated scale: effective code contribution exactly a*w.
            exp=127+{2:1,3:3}.get(fmt,0)
            header=struct.pack("<8I",fmt,wire,fold,m,g,BITS[fmt],exp,127)
            with (area/"vectors.bin").open("wb") as f:
                f.write(header+z.tobytes()+a.tobytes()+native.tobytes()+gold.astype("<i8").tobytes())
            panel=np.zeros((g//(4*fold),64),np.int8)
            for j in range(len(panel)):
                for row in range(m):
                    for r in range(fold):
                        col=4*(j*fold+r)
                        panel[j,(row*fold+r)*4:(row*fold+r)*4+4]=a[row,col:col+4]
            words(area/"a.hex",panel.view(np.uint8))
            for k in range(2):
                raw=np.zeros((len(panel),128),np.uint8)
                raw[:,:fold*64]=native[k].reshape(len(panel),fold*64)
                words(area/f"b{k}.hex",raw)
            words(area/"expected.hex",gold.transpose(1,0,2).reshape(m,32).astype("<i8").view(np.uint8).reshape(m,256))
            (area/"metadata.txt").write_text(f"{wire} {fold} {m} {g} {exp} {int.from_bytes(pack(z,4),'little'):016x}\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    create(p.parse_args().out)
