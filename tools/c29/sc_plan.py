"""Bank-3 TC result placement and batched QKV TC/SC/TMA schedules."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import struct

from firmware.gen2_npc.build import link_text,sc,tma
from tools.c27.waits import Access,tma_footprint
from tools.c28.plan import DEFAULT_DDR,Layout,Plan,write_image
from tools.c29.sc_vectors import desc
from tools.c29.tma_blocks import Geometry,projection_blocks

SCRATCH_BASE=0x1e0000
SCRATCH_SLOT=0x8000
TC_PARTIAL=64
SC_RESULT=0x4000
A_BASE=0x0c0000
SCALE_OFF=0x01000000
A_OFF=0x01100000
HEADER_OFF=0x01200000
RESULT_OFF=0x01300000
POOL_END=0x01400000


class ProjectionPlan(Plan):
    """Allow TC result writes in the SC arena; TC inputs still use banks 1/2."""

    def tc(self,name,descriptor):
        value=int.from_bytes(descriptor,"little")
        addr=[(value>>(22*j))&0x3fffff for j in range(5)]
        m=(value>>110)&31
        fold=1+((value>>115)&1)
        g=32<<((value>>116)&3)
        panels=g//(4*fold)
        read=tuple(Access("sram",a,n) for a,n in zip(addr[:4],(192,panels*64,panels*fold*64,panels*fold*64)))
        output=Access("sram",addr[4],m*192,True)
        if self.layout.owner(output.start,output.size).name!="sc":
            raise ValueError("C29 QKV TC output must be in the bank-3 SC arena")
        self.add(name,3,value,read)
        self.commands[-1]=replace(self.commands[-1],accesses=read+(output,))

    def reduce(self,name,base,g):
        accesses=(Access("sram",base,64),Access("sram",base+TC_PARTIAL,g*192),
                  Access("sram",base+SC_RESULT,128,True))
        self.add(name,5,sc(0,base,15),accesses)

    def stage_scales(self,name,queue,local,off,count,row_stride):
        descriptor=tma(self.base,off,local,1)
        descriptor|=(count-1)<<114 | 64<<138 | row_stride<<186
        self.add(name,queue,descriptor,tma_footprint(queue,descriptor,self.mpu))


def with_addresses(geo,sched,panel,slot):
    v=int.from_bytes(desc(geo.fmt,geo.group),"little") & ~((1<<110)-1)
    addrs=(sched["config"],panel,sched["b0"],sched["b1"],
           slot+TC_PARTIAL+192*sched["group_index"])
    return (v|sum(a<<(22*j) for j,a in enumerate(addrs))).to_bytes(32,"little")


def schedule(out,code,fmt,stage_runtime_scales=True):
    if fmt not in (1,2):
        raise ValueError("QKV supports W4+zp or MXFP4")
    geo=Geometry(6144,2048,64 if fmt==1 else 32,fmt)
    blocks=list(projection_blocks(geo,64*1024,DEFAULT_DDR,0))
    mg=geo.k_groups
    a_bytes=geo.columns*8
    a_per=a_bytes//mg
    fmt_name="w4" if fmt==1 else "mx"
    if out is not None:
        out.mkdir(exist_ok=True,parents=True)
    total=Counter()
    counts=[]
    for first in range(0,len(blocks),4):
        batch=blocks[first:first+4]
        p=ProjectionPlan(Layout.load(),DEFAULT_DDR,POOL_END)
        if first==0:
            p.tma("activation",0,A_OFF,A_BASE,a_bytes)
            for slot in (0,1):
                p.tma(f"sc_header_{slot}",slot,HEADER_OFF,SCRATCH_BASE+slot*SCRATCH_SLOT,64)
        for b in batch:
            p.tma(f"weight_{b.index}",b.queue,b.ddr_offset,b.local,b.bytes)
            if stage_runtime_scales:
                # The group-scale source restarts at every output tile boundary.
                todo,index=b.jobs,0
                while todo:
                    kg=(b.first_job+index)%mg
                    take=min(todo,mg-kg)
                    p.stage_scales(f"as_{b.index}_{index}",b.queue,b.local+index*geo.job_bytes+128,
                                   SCALE_OFF+kg*64,take,geo.job_bytes)
                    todo-=take
                    index+=take
            for s in b.jobs_from(geo):
                k=s["group_index"]
                tile=s["output_column"]//32
                sc_base=SCRATCH_BASE+(tile%2)*SCRATCH_SLOT
                panel=A_BASE+k*a_per
                p.tc(f"tc_{tile}_{k}",with_addresses(geo,s,panel,sc_base))
                if k==mg-1:
                    p.reduce(f"sc_{tile}",sc_base,mg)
                    p.tma(f"out_{tile}",2,RESULT_OFF+128*tile,sc_base+SC_RESULT,128)
        if code is not None:
            image,_=p.emit(code)
            folder=out/f"batch-{first//4:03}"
            folder.mkdir(exist_ok=False)
            write_image(folder,image)
            # The descriptor graph carries exact C27 relative waits and fences.
            (folder/"program.json").write_text(json.dumps(p.describe(),separators=(",",":"))+"\n")
        from_batch=Counter(c.queue for c in p.commands)
        counts.append(dict(first_block=first,blocks=len(batch),pushes=len(p.commands),
                           records=(len(image)-1152)//64 if code is not None else None))
        total.update(from_batch)
    result=dict(format=fmt_name,group=geo.group,tc_jobs=total[3],sc_jobs=total[5],
                ld0=total[0],ld1=total[1],st=total[2],total_pushes=sum(total.values()),
                batch_count=len(counts),max_batch_pushes=max(x["pushes"] for x in counts),
                max_batch_records=max((x["records"] or 0) for x in counts),batches=counts,
                offsets=dict(weights=0,activation=A_OFF,scale_lines=SCALE_OFF,sc_header=HEADER_OFF,fp32=RESULT_OFF),
                typed_note="Generated descriptors; no full shared-Tile cycle or board claim.")
    if out:
        (out/"schedule.json").write_text(json.dumps(result,indent=2)+"\n")
        (out/"sc-header.bin").write_bytes(struct.pack("<I",mg).ljust(64,b"\0"))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("npc_object",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--format",type=int,choices=(1,2),required=True)
    a=p.parse_args()
    info=schedule(a.out,link_text(a.npc_object),a.format)
    print({k:v for k,v in info.items() if k!="batches"})


if __name__=="__main__":
    main()
