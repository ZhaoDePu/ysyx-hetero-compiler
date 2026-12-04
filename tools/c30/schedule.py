
"""Emit bounded Gen2.1 M=1 projection programs directly from immutable C30 weights."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import struct

from firmware.gen2_npc.build import fence, link_text, push, tma
from tools.c27.waits import Access, Command, compile_waits
from tools.c30.pack import BASE, layout
from tools.gen2_pack import FORMATS

ACT = 0x20000
OUT = 0x180000
TCM = 16384
TABLE = 1152
AUDIT = (TCM - TABLE) // 64
WEIGHT_MAX = 65536


def tiles_per_program(weight_bytes):
    weight_chunks = (weight_bytes+WEIGHT_MAX-1)//WEIGHT_MAX
    return (AUDIT-2)//(weight_chunks+3)


@dataclass(frozen=True)
class Issue:
    cmd: Command
    descriptor: int
    logical_bytes: int


def accesses(lo, hi, write=False, space="sram"):
    return Access(space, lo, hi-lo, write)


def transfer(name, queue, ddr, sram, span, rows=1, ext_stride=0, local_stride=0):
    """Make a positive-stride hardware rectangle and its conservative byte footprint."""
    if (ddr | sram | span | ext_stride | local_stride) & 63 or not 1 <= rows <= 4096:
        raise ValueError("unaligned rectangle or invalid count")
    if not 0 < span <= WEIGHT_MAX or rows > 1 and (ext_stride < span or local_stride < span):
        raise ValueError("invalid rectangle overlap or length")
    if ext_stride >= 1 << 24 or local_stride >= 1 << 22:
        raise ValueError("rectangle stride exceeds descriptor")
    de, se = ddr+ext_stride*(rows-1)+span, sram+local_stride*(rows-1)+span
    d = tma(ddr, 0, sram, span//64)
    d |= (rows-1)<<114 | ext_stride<<138 | local_stride<<186
    returning = queue == 2
    fs = (accesses(ddr,de,returning,"ddr"),accesses(sram,se,not returning))
    return Issue(Command(name,queue,fs),d,rows*span)


def tc(name, fmt, g, count, buf, output):
    w, cfg = buf["weight"], buf["configuration"]
    addresses = [cfg[0], ACT, w[0], w[0]+g*8, output]
    if any(a & 63 or not 0 <= a < 2**21 for a in addresses):
        raise ValueError("TC addresses must remain aligned and in SRAM")
    d = sum(a<<(22*i) for i,a in enumerate(addresses))
    d |= 1<<110 | 1<<115 | int(g==64)<<116
    d |= FORMATS[fmt]*9<<118
    d |= (0 if fmt==1 else 10)<<124
    d |= 254<<130 | 7<<158 | 3<<161 | (count-1)<<163
    for bit,stride in zip((173,185,197,209),(3,g//8,buf["b0_stride_lines"],buf["b1_stride_lines"])):
        d |= stride<<bit
    f = (accesses(*w),accesses(*cfg),accesses(ACT,ACT+count*g*8),accesses(output,output+128,True))
    return Issue(Command(name,3,f),d,0)


def programs(manifest, tensor, context):
    """Encode direct weight, scale and activation jobs. Output is raw saturated Q16.16."""
    m = manifest["matrices"][tensor]
    fmt, g, n = manifest["format"], m["group"], m["rows"]
    groups, record = m["groups"], m["dense_record_bytes"]
    if manifest["schema"]!="C30Gen21Dense/1" or (fmt,g) not in ((1,64),(2,32)):
        raise ValueError("wrong native pack format")
    tiles = (n+31)//32
    width = record*groups
    start = m["offset"]
    if manifest["physical_base"]!=BASE or start%4096 or m["cols"]!=g*groups or m["end"]!=start+tiles*width:
        raise ValueError("weight geometry inconsistent with native pack")
    if not 4096<=start<m["end"]<=manifest["bytes"] or record!=g*16+128:
        raise ValueError("weight extent outside image or native LD bound")
    a,b = next(p for p in manifest["contexts"] if p["context"]==context)["spans"]["work"]
    panel_bytes = groups*g*8
    scale_base = a+panel_bytes
    output_base = scale_base+groups*64
    if output_base+tiles*128>b or ACT+panel_bytes>0x80000:
        raise ValueError("activation/scale/output exceed work arena")
    step = tiles_per_program(width)
    if step<1:
        raise ValueError("one tile exceeds the expanded NPC program window")
    for first in range(0,tiles,step):
        last = min(first+step,tiles)
        jobs = [transfer("activation",0,BASE+a,ACT,panel_bytes)]
        for t in range(first,last):
            slot = (t-first)%2
            buf = layout(groups,g,slot+1)
            src = BASE+start+t*width
            weight = buf["weight"][0]
            cfg = buf["configuration"][0]
            name = f"tile{t}"
            for offset in range(0,width,WEIGHT_MAX):
                jobs.append(transfer(f"{name}.weight{offset}",slot,src+offset,weight+offset,
                                     min(WEIGHT_MAX,width-offset)))
            jobs.extend((
                transfer(name+".static",slot,src+g*16,cfg,128,groups,record,192),
                transfer(name+".scale",slot,BASE+scale_base,cfg+128,64,groups,64,192),
                tc(name,fmt,g,groups,buf,OUT+(t-first)*128),
            ))
        jobs.append(transfer("output",2,BASE+output_base+first*128,OUT,(last-first)*128))
        yield (first,last,jobs)


def image(program, npc):
    if not 0<len(npc)<=1024 or len(npc)%4:
        raise ValueError("bad NPC image")
    audit = compile_waits([j.cmd for j in program])
    records = []
    details = []
    for j, ev in zip(program,audit):
        if ev.fence:
            records.append(fence(ev.fence))
        records.append(push(ev.queue,j.descriptor,tuple((q,n,True) for q,n in ev.waits)))
        details.append(dict(name=ev.name,queue=ev.queue,ticket=ev.ticket,waits=ev.waits,fence=ev.fence,
                            descriptor=f"{j.descriptor:064x}",footprint=[vars(v) for v in j.cmd.accesses],
                            logical_bytes=j.logical_bytes))
    if len(records)>AUDIT:
        raise ValueError("expanded command list overflows 16 KiB TCM")
    data = npc.ljust(1024,b"\0")+struct.pack("<III",TABLE,len(records),0)
    return data.ljust(TABLE,b"\0")+b"".join(records),details


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_json",type=Path)
    p.add_argument("tensor")
    p.add_argument("output",type=Path)
    p.add_argument("--npc-object",type=Path,required=True,help="RV32E object assembled from mailbox_npc.S")
    p.add_argument("--context",choices=(128,2048),type=int,default=128)
    p.add_argument("--first",action="store_true",help="emit only the first bounded segment")
    args = p.parse_args()
    manifest = json.loads(args.model_json.read_bytes())
    npc = link_text(args.npc_object)
    args.output.mkdir(parents=True,exist_ok=True)
    for first,last,jobs in programs(manifest,args.tensor,args.context):
        blob, ledger = image(jobs,npc)
        (args.output/f"tiles-{first}-{last}.bin").write_bytes(blob)
        (args.output/f"tiles-{first}-{last}.json").write_text(json.dumps(ledger,indent=2)+"\n")
        if args.first:
            break


if __name__=="__main__":
    main()
