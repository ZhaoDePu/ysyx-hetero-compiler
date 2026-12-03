"""Convert the first frozen M1 packet into the C28 four-state adapter replay."""
import argparse
from pathlib import Path
import struct


def convert(src,out):
    p=src.read_bytes()
    magic,jobs=struct.unpack_from("<4sI",p)
    if magic!=b"TC29" or not jobs:
        raise ValueError("bad TC29 fixture")
    desc=p[8:40]
    value=int.from_bytes(desc,"little")
    g=32<<((value>>116)&3)
    fold=1+((value>>115)&1)
    m=(value>>110)&31
    if m!=1:
        raise ValueError("expected an M=1 fixture")
    n=g//(4*fold)
    counts=(3,n,n*fold,n*fold,3)
    rows=[f"0 {sum(counts[:4])} 3 1 0"]
    off=40
    for i,c in enumerate(counts):
        base=(value>>(22*i))&0x3fffff
        for j in range(c):
            data=p[off:off+64]
            if len(data)!=64:
                raise ValueError("short fixture")
            rows.append(f"{base//64+j:x} {data[::-1].hex()}")
            off+=64
    rows.append(desc[::-1].hex())
    out.write_text("\n".join(rows)+"\n")
    return p[:4]+struct.pack("<I",1)+p[8:off]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","vector","binary"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    a.binary.write_bytes(convert(a.source,a.vector))


if __name__=="__main__":
    main()
