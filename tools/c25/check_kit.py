"""Portable plus-model-free C25 verifier. Only Python's standard library is needed."""
from hashlib import sha256
import json
import re
from pathlib import Path
import struct
import sys


def golden_tc(path):
    blob=path.read_bytes()
    fmt,wire,fold,m,g,bits,exp,ae=struct.unpack_from("<8I",blob)
    if not 0<=fmt<5 or (wire,bits,exp)!=((0,8,127),(2,4,127),(3,4,128),(4,6,130),(5,2,127))[fmt]:
        raise ValueError("unsupported wire")
    if fold not in (1,2) or m!=4 or ae!=127 or g!=32:
        raise ValueError("invalid fixture geometry")
    if len(blob)!=48+m*g+2*(g//4)*64+2*m*16*8:
        raise ValueError("fixture size mismatch")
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
    fixtures={Path(f"golden/tc/fmt{fmt}-f{f}/vectors.bin") for fmt in range(5) for f in (1,2)}
    if not fixtures<=set(pairs):
        raise ValueError("manifest omits required TC vectors")
    fw=root/"firmware"
    actual=(fw/"npc_bringup.bin").read_bytes()
    elf=(fw/"npc_bringup.elf").read_bytes()
    eh=struct.unpack_from("<16sHHIIIIIHHHHHH",elf)
    ph=struct.unpack_from("<8I",elf,eh[5])
    if eh[0][:7]!=b"\x7fELF\x01\x01\x01" or eh[1:3]!=(2,243) or eh[4]!=0 or eh[7]!=8 or (
        ph!=(1,128,0,0,len(actual),len(actual),5,4) or elf[128:]!=actual or len(actual)>16384
    ):
        raise ValueError("NPC image and RV32E ELF disagree")
    vc=(fw/"vc_ucode.bin").read_bytes()
    oracle=root/"golden"/"official"
    words=[int(x,16) for x in (oracle/"vc_ucode.hex").read_text().split()]
    if len(vc)!=856 or struct.pack(f"<{len(words)}I",*words)!=vc:
        raise ValueError("VC binary differs from Stage 0")
    entries=json.loads((fw/"vc_entries.json").read_text())
    expected={n.lower():int(pc) for n,pc in re.findall(r"VC_(\w+)=(\d+)",(oracle/"vc_entries.svh").read_text())
              if n!="WORDS"}
    if len(entries)!=14 or entries!=expected:
        raise ValueError("VC entry table differs from Stage 0")
    for path in sorted(fixtures):
        golden_tc(root/path)
    print(f"Python kit checksum {len(pairs)}/{len(pairs)}, {len(fixtures)} TC vectors PASS")


if __name__=="__main__":
    check(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1])
