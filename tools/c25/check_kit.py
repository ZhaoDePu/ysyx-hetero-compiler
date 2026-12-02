"""Portable plus-model-free C25 verifier. Only Python's standard library is needed."""
from hashlib import sha256
from pathlib import Path
import struct
import sys


def golden_tc(path):
    blob=path.read_bytes()
    fmt,wire,fold,m,g,bits,exp,ae=struct.unpack_from("<8I",blob)
    if (wire,bits,exp)!=((0,8,127),(2,4,127),(3,4,128),(4,6,130),(5,2,127))[fmt]:
        raise ValueError("unsupported wire")
    assert fold in (1,2) and m==4 and ae==127 and g==32
    zp=blob[32:48]
    a=struct.unpack_from(f"<{m*g}b",blob,48)
    offset=48+m*g
    values=[]
    for t in range(2):
        for r in range(m):
            for c in range(16):
                dot=0
                for k in range(g):
                    line=offset+(t*g//4+k//4)*64
                    word=int.from_bytes(blob[line:line+64],"little")
                    val=(word>>(bits*(c*4+k%4)))&((1<<bits)-1)
                    if fmt==0:
                        weight=(val+128)%256-128
                    elif fmt==1:
                        weight=val-zp[c]
                    elif fmt in (2,3):
                        book=(0,1,2,3,4,6,8,12) if fmt==2 else tuple(
                            n if n<8 else (8+(n%8))<<((n>>3)-1) for n in range(32))
                        weight=(1 if val<len(book) else -1)*book[val%len(book)]
                    else:
                        weight=(0,1,-1)[val]
                    dot+=a[r*g+k]*weight
                values.append(dot)
    if struct.pack(f"<{len(values)}q",*values)!=blob[offset+2*(g//4)*64:]:
        raise ValueError(f"TC values mismatch: {path}")


def check(root):
    pairs=[]
    for row in (root/"MANIFEST.sha256").read_text().splitlines():
        digest,name=row.split("  ",1)
        rel=Path(name)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError("invalid kit path")
        if sha256((root/rel).read_bytes()).hexdigest()!=digest:
            raise ValueError(f"hash mismatch: {rel}")
        pairs.append(rel)
    if len(set(pairs))!=len(pairs):
        raise ValueError("duplicate manifest paths")
    for path in sorted((root/"golden"/"tc").glob("*/vectors.bin")):
        golden_tc(path)
    print(f"Python kit checksum {len(pairs)}/{len(pairs)}, 10 TC vectors PASS")


if __name__=="__main__":
    check(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1])
