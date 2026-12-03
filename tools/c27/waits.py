"""Generate Gen2 relative VQ waits from byte footprints and explicit data edges."""
from dataclasses import dataclass

QUEUES=7
APERTURES={"sram":(0,1<<21),"ddr":(0,1<<48)}


@dataclass(frozen=True)
class Access:
    space:str
    start:int
    size:int
    write:bool=False

    def __post_init__(self):
        bounds=APERTURES.get(self.space)
        if not bounds or self.size<=0 or not bounds[0]<=self.start<self.start+self.size<=bounds[1]:
            raise ValueError("footprint outside architectural aperture")

    def conflicts(self,other):
        return (self.space==other.space and (self.write or other.write)
                and self.start<other.start+other.size and other.start<self.start+self.size)


@dataclass(frozen=True)
class Command:
    name:str
    queue:int
    accesses:tuple=()
    after:tuple=()


@dataclass(frozen=True)
class Emission:
    name:str
    queue:int
    ticket:int
    waits:tuple
    fence:int=0


def compile_waits(commands):
    issued=[0]*QUEUES
    frontier=[]
    known={}
    drained=[0]*QUEUES
    output=[]
    for cmd in commands:
        if not 0<=cmd.queue<QUEUES or cmd.name in known:
            raise ValueError("bad queue or duplicate command")
        if any(tag not in known for tag in cmd.after):
            raise ValueError("forward, ambiguous or unknown dependency")
        required={}

        def mark(q,n):
            if q!=cmd.queue and n>drained[q]:
                required[q]=max(n,required.get(q,0))

        for label in cmd.after:
            mark(*known[label])
        for prior,q,n in frontier:
            if any(x.conflicts(y) for x in cmd.accesses for y in prior):
                mark(q,n)
        fence=0
        if len(required)>3:
            # VQ dependencies are limited to three queue tickets. A blocking
            # NPC FENCE drains hazards before the push when fan-in is wider.
            fence=sum(1<<q for q in required)
            for q in required:
                drained[q]=issued[q]
            required.clear()
        waits=tuple((q,issued[q]-n+1) for q,n in sorted(required.items()))
        issued[cmd.queue]+=1
        if issued[cmd.queue]>0xffffffff:
            raise ValueError("queue ticket wrap")
        ticket=issued[cmd.queue]
        known[cmd.name]=cmd.queue,ticket
        frontier.append((cmd.accesses,cmd.queue,ticket))
        output.append(Emission(cmd.name,cmd.queue,ticket,waits,fence))
    return output


def check_branches(branches, suffix=()):
    """Resolve each alternative in isolation, then validate the joined suffix."""
    if not branches:
        raise ValueError("missing alternatives")
    files=[tuple(arm) for arm in branches]
    result=[]
    for arm in files:
        result.append(compile_waits(arm+tuple(suffix)))
    shape=lambda arm: tuple(sum(cmd.queue==q for cmd in arm) for q in range(QUEUES))
    if len({shape(arm) for arm in files})!=1:
        raise ValueError("branch path emits a different count on at least one queue")
    common=None
    for arm,code in zip(files,result):
        end=tuple(code[len(arm):])
        if common is not None and end!=common:
            raise ValueError("joined suffix requires incompatible relative tickets")
        common=end
    return result


def tma_footprint(queue,descriptor,mpu,*,ring_mask=None,page_offset=None,expert_offset=None):
    """Conservative byte intervals for a frozen v1 TMA descriptor and its bindings."""
    if queue not in (0,1,2) or not 0<=descriptor<1<<256:
        raise ValueError("invalid TMA descriptor or queue")

    def field(lo,width):
        return (descriptor>>lo)&((1<<width)-1)

    mask=field(230,1)
    window=field(250,3)
    if window not in mpu:
        raise ValueError("TMA MPU window is not enabled")
    if (field(248,1) and expert_offset is None) or (field(249,1) and page_offset is None):
        raise ValueError("TMA dynamic address requires a stable epoch binding")
    deltas=(expert_offset if field(248,1) else 0,page_offset if field(249,1) else 0)
    if any(not 0<=x<1<<32 for x in deltas):
        raise ValueError("TMA dynamic offset outside uint32")
    base,offset,local=field(0,48),field(48,32)+sum(deltas),field(80,22)
    size=(field(102,12)+1)*64
    rows,planes=field(114,12),field(126,12)
    er,ep,lr,lp=field(138,24),field(162,24),field(186,22),field(208,22)
    align=(base+offset)|local|(er if rows else 0)|(ep if planes else 0)
    align|=(lr if rows else 0)|(lp if planes else 0)
    if align&63 or local<16384:
        raise ValueError("unaligned TMA descriptor or overlapping TCM")
    local_end=local+lr*rows+lp*planes+size
    ext_size=er*rows+ep*planes+size
    if mask:
        if ring_mask is None or not 63<=ring_mask<1<<32 or ring_mask&(ring_mask+1):
            raise ValueError("TMA ring requires a valid mask")
        # A wrapped walk may touch both ends, so include the entire ring.
        ext_start,ext_end=base,base+ring_mask+1
    else:
        if offset+ext_size>1<<32:
            raise ValueError("TMA byte offset overflows uint32")
        ext_start,ext_end=base+offset,base+offset+ext_size
    low,high=mpu[window]  # Half-open compiler MPU interval.
    if not low<=ext_start<ext_end<=high:
        raise ValueError("TMA rectangle extends beyond MPU window")
    return (Access("ddr",ext_start,ext_end-ext_start,queue==2),
            Access("sram",local,local_end-local,queue!=2))


def encode_firmware(commands,descriptors):
    """Use the existing Gen2 NPC table encoder for validated descriptors."""
    from firmware.gen2_npc.build import fence,push

    code=compile_waits(commands)
    if len(code)!=len(descriptors):
        raise ValueError("descriptor and schedule lengths differ")
    out=bytearray()
    for entry,descriptor in zip(code,descriptors):
        if entry.fence:
            out.extend(fence(entry.fence))
        out.extend(push(entry.queue,descriptor,tuple((q,d,True) for q,d in entry.waits)))
    return bytes(out)


def main():
    import argparse
    import dataclasses
    import json
    from pathlib import Path

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program",type=Path,help="JSON commands or branches/suffix")
    parser.add_argument("--firmware-records",type=Path,help="emit Gen2 NPC records for a linear schedule")
    args=parser.parse_args()
    raw=json.loads(args.program.read_text())
    mpu={int(window):bounds for window,bounds in raw.get("mpu",{}).items()}
    def descriptor(item):
        value=item["descriptor"]
        return int(value,0) if isinstance(value,str) else value

    def parse(items):
        commands=[]
        for item in items:
            q=item["queue"]
            if q in (0,1,2) and "descriptor" in item:
                uses=tma_footprint(q,descriptor(item),mpu,**item.get("bindings",{}))
            else:
                if "descriptor" in item and "accesses" not in item:
                    raise ValueError("compute descriptor requires lowered memory footprints")
                uses=tuple(Access(**x) for x in item.get("accesses",[]))
            commands.append(Command(item["name"],q,uses,tuple(item.get("after",[]))))
        return commands

    if "commands" in raw:
        commands=parse(raw["commands"])
        checked=[compile_waits(commands)]
        if args.firmware_records:
            code=encode_firmware(commands,[descriptor(item) for item in raw["commands"]])
            with args.firmware_records.open("xb") as out:
                out.write(code)
    else:
        if args.firmware_records:
            parser.error("select a branch before emitting firmware records")
        checked=check_branches([parse(arm) for arm in raw["branches"]],parse(raw.get("suffix",[])))
    print(json.dumps([[dataclasses.asdict(item) for item in arm] for arm in checked],indent=2))


if __name__=="__main__":
    main()
