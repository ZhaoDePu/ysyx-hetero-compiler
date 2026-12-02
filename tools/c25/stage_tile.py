"""Emit the byte-exact Stage 0 stream lanes from a compact Gen2 model tile."""
import argparse
import json
from pathlib import Path
import struct
import numpy as np

from tools.gen2_pack import FORMATS, native_panels, pack, unpack


def read_tile(path,record,fmt,gidx,first,fold,m):
    g,n,k=record["group"],record["rows"],record["columns"]
    if fmt not in (1,2) or record["wire"]!=FORMATS[fmt] or not 0<=gidx<k//g or first%16 or not 0<=first<n:
        raise ValueError("invalid format or aligned output tile")
    count=min(16,n-first)
    start=gidx*n+first
    sbytes = 2 if fmt == 1 else 1
    if g not in ((32,64) if fmt == 1 else (32,)):
        raise ValueError("group differs from format")
    compressed=np.zeros((16,g//2),np.uint8)
    scale=np.full(16,0x3c00 if fmt==1 else 127,dtype="<u2")
    zeros=np.zeros(16,np.uint8)
    extent=path.stat().st_size
    if not 0<=record["packed"]<record["scale"]<record["end"]<=extent:
        raise ValueError("record outside image")
    with path.open("rb") as f:
        header=struct.unpack("<8s14I",f.read(64))
        if header[0]!=b"VPKG2QW\0" or header[2]!=g or (header[11]!=fmt and not (header[11]==3 and g==32)):
            raise ValueError("record and vpack header disagree")
        def part(name,width,limit):
            off=record[name]+start*width
            stop=off+count*width
            if off<64 or not off<stop<=limit:
                raise ValueError("tile range exceeds tensor")
            f.seek(off)
            return f.read(count*width)
        compressed[:count]=np.frombuffer(part("packed",g//2,record["scale"]),dtype=np.uint8).reshape(count,g//2)
        scale_end=record["zero"] if fmt==1 else record["end"]
        scale[:count]=np.frombuffer(part("scale",sbytes,scale_end),dtype="<u2" if fmt==1 else "u1")
        if fmt==1:
            zeros[:count]=np.frombuffer(part("zero",1,record["end"]),dtype="u1")
        if np.any(zeros>15) or np.any(scale[:count]>=(0x7c00 if fmt==1 else 255)):
            raise ValueError("invalid Stage 0 scale or zero point")
    panels=native_panels(unpack(compressed,4),fmt,g,fold,m)
    return dict(metadata=dict(sdk_format=fmt,wire_format=FORMATS[fmt],scale_code=0 if fmt==1 else 2,
                             group=g,group_index=gidx,first_column=first,valid_columns=count,
                             folded_lines=fold,logical_rows=m,panel_count=len(panels)),
                panels=panels.tobytes(),scales=scale.tobytes(),zeros=pack(zeros,4).tobytes())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path)
    p.add_argument("metadata",type=Path)
    p.add_argument("name")
    p.add_argument("out",type=Path)
    p.add_argument("--group-index",type=int,default=0)
    p.add_argument("--first-column",type=int,default=0)
    p.add_argument("--fold",type=int,choices=(1,2),default=2)
    p.add_argument("--m",type=int,default=4)
    a=p.parse_args()
    meta=json.loads(a.metadata.read_text())
    record=meta["matrices"][a.name]
    r=read_tile(a.image,record,FORMATS.index(record["wire"]),a.group_index,a.first_column,a.fold,a.m)
    a.out.mkdir(parents=True,exist_ok=True)
    for key in ("panels","scales","zeros"):
        (a.out/f"{key}.bin").write_bytes(r[key])
    (a.out/"format.json").write_text(json.dumps(r["metadata"],indent=2)+"\n")


if __name__=="__main__":
    main()
