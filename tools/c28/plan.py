"""Validate a Gen2 single-Tile layout and lower concrete work to NPC firmware."""
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
import struct

from firmware.gen2_npc.build import audit, elf, fence, tma
from tools.c27.waits import Access, Command, compile_waits, encode_firmware, tma_footprint

BEAT=64
IMAGE=16384
CODE=1024
HEADER=128
LIMIT=(IMAGE-CODE-HEADER)//BEAT
DEFAULT_DDR=0x800000000
DDR_BYTES=256*1024
QUEUE_NAMES=("LD0","LD1","ST","TC","VC","SC","NET")


@dataclass(frozen=True)
class Region:
    name:str
    bank:int
    start:int
    end:int


class Layout:
    def __init__(self,config):
        if (config["bank_bytes"],config["banks"],config["alignment"])!=(1<<19,4,BEAT):
            raise ValueError("unexpected SRAM geometry")
        if config["npc"]!={"code_bytes":CODE,"header_bytes":HEADER,"record_bytes":BEAT,"record_limit":LIMIT}:
            raise ValueError("unexpected NPC limits")
        self.regions={}
        if len(config["groups"])!=4:
            raise ValueError("four groups required")
        for bank,items in enumerate(config["groups"]):
            start=bank<<19
            for name,size in items:
                length=int(size,0)
                end=start+length
                if name in self.regions or length<=0 or length%BEAT or end>(bank+1)<<19:
                    raise ValueError("region duplicates, alignment, or bank overflow")
                self.regions[name]=Region(name,bank,start,end)
                start=end
        if self.region("tcm")!=Region("tcm",0,0,IMAGE):
            raise ValueError("TCM address and capacity changed")
        if [self.region(k).bank for k in ("weight0","weight1","sc")]!=[1,2,3]:
            raise ValueError("TC ping/pong or SC port moved")

    @classmethod
    def load(cls):
        return cls(json.loads(Path(__file__).with_name("layout.json").read_text()))

    def region(self,name):
        return self.regions[name]

    def claim(self,name,offset,size):
        r=self.region(name)
        if offset<0 or size<=0 or (offset|size)%BEAT or r.start+offset+size>r.end:
            raise ValueError(f"invalid allocation in {name}")
        return r.start+offset

    def owner(self,start,size):
        if (start|size)%BEAT or size<=0:
            raise ValueError("SRAM spans must align to 64 B")
        for r in self.regions.values():
            if r.name!="tcm" and r.start<=start<start+size<=r.end:
                return r
        raise ValueError(f"SRAM span {(hex(start),size)} crosses a boundary")

    def live_ranges(self,items):
        placed=[]
        for name,off,size,begin,end in items:
            start=self.claim(name,off,size)
            if not 0<=begin<end:
                raise ValueError("invalid live interval")
            if any(start<b and a<start+size and begin<finish and first<end
                   for a,b,first,finish in placed):
                raise ValueError("overlapping live SRAM allocations")
            placed.append((start,start+size,begin,end))

    def verify_markdown(self,path):
        pairs=[(int(b),int(s,16),int(e,16)) for b,s,e in
               re.findall(r"^\|\s*([0-3])\s*\|\s*(0x[0-9a-fA-F]+)[–—-](0x[0-9a-fA-F]+)\s*\|",
                          path.read_text(encoding="utf-8"),re.MULTILINE)]
        own=[(r.bank,r.start,r.end) for r in self.regions.values()]
        if pairs!=own:
            raise ValueError("layout differs from C26 MAPPING.md")
        return len(own)


class Plan:
    def __init__(self,layout,base,ddr_bytes=DDR_BYTES):
        if base<0 or base%BEAT or ddr_bytes<=0 or ddr_bytes%BEAT or base+ddr_bytes>1<<48:
            raise ValueError("DDR pool geometry")
        self.layout=layout
        self.base=base
        self.mpu={0:(base,base+ddr_bytes)}
        self.commands=[]
        self.descriptors=[]

    def add(self,name,queue,descriptor,accesses,after=()):
        for a in accesses:
            if a.space=="sram":
                region=self.layout.owner(a.start,a.size)
                if queue==3 and region.bank not in (1,2):
                    raise ValueError("TC owns only banks 1 and 2")
                if queue==5 and region.name!="sc":
                    raise ValueError("SC may only use the side-port region")
            elif a.start<self.mpu[0][0] or a.start+a.size>self.mpu[0][1]:
                raise ValueError("DDR footprint outside MPU window")
        self.commands.append(Command(name,queue,tuple(accesses),tuple(after)))
        self.descriptors.append(descriptor)

    def tma(self,name,queue,ddr_offset,sram,size):
        if (ddr_offset|sram|size)%BEAT:
            raise ValueError("unaligned transfer")
        d=tma(self.base,ddr_offset,sram,size//BEAT)
        self.add(name,queue,d,tma_footprint(queue,d,self.mpu))

    def describe(self):
        code=compile_waits(self.commands)
        result=[]
        for idx,item in enumerate(code):
            cmd=self.commands[idx]
            reason=[]
            for prior in self.commands[:idx]:
                if prior.name in cmd.after or any(a.conflicts(b) for a in cmd.accesses for b in prior.accesses):
                    reason.append({"name":prior.name,"type":"queue_order" if prior.queue==cmd.queue else
                                   "explicit" if prior.name in cmd.after else "memory"})
            result.append({"name":cmd.name,"queue":QUEUE_NAMES[cmd.queue],"ticket":item.ticket,
                           "descriptor":f"0x{self.descriptors[idx]:064x}",
                           "accesses":[dict(vars(a),bank=(a.start>>19) if a.space=="sram" else None)
                                       for a in cmd.accesses],
                           "waits":[{"queue":QUEUE_NAMES[q],"distance":dist} for q,dist in item.waits],
                           "fence_mask":item.fence,"predecessors":reason})
        return result

    def coverage(self):
        beats=[set() for _ in range(4)]
        for cmd in self.commands:
            for a in cmd.accesses:
                if a.space=="sram":
                    beats[a.start>>19].update(range(a.start,a.start+a.size,BEAT))
        return [len(b)*BEAT for b in beats]

    def emit(self,code):
        records=encode_firmware(self.commands,self.descriptors)
        if self.commands:
            mask=sum(1<<i for i in {cmd.queue for cmd in self.commands})
            records+=fence(mask)
        return make_image(code,records),dict(Counter(QUEUE_NAMES[c.queue] for c in self.commands))


def make_image(code,records):
    audit(code)
    if len(records)%BEAT or len(records)//BEAT>LIMIT:
        raise ValueError("TCM allows at most 238 aligned 64 B records")
    header=struct.pack("<4I",CODE+HEADER,len(records)//BEAT,0,0).ljust(HEADER,b"\0")
    return code.ljust(CODE,b"\0")+header+records


def write_image(out,image):
    (out/"npc.bin").write_bytes(image)
    (out/"npc.elf").write_bytes(elf(image))
    (out/"npc.hex").write_text("".join(f"{image[i:i+64][::-1].hex()}\n" for i in range(0,len(image),64)))
