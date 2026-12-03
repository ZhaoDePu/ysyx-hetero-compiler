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


def main():
    import argparse
    import dataclasses
    import json
    from pathlib import Path

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program",type=Path,help="JSON commands or branches/suffix")
    args=parser.parse_args()
    raw=json.loads(args.program.read_text())
    def parse(items):
        return [Command(item["name"],item["queue"],
                        tuple(Access(**x) for x in item.get("accesses",[])),
                        tuple(item.get("after",[]))) for item in items]
    if "commands" in raw:
        checked=[compile_waits(parse(raw["commands"]))]
    else:
        checked=check_branches([parse(arm) for arm in raw["branches"]],parse(raw.get("suffix",[])))
    print(json.dumps([[dataclasses.asdict(item) for item in arm] for arm in checked],indent=2))


if __name__=="__main__":
    main()
