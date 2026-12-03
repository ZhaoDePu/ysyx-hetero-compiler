"""Executable Tile subset with exact memory effects, posted/retired tickets and AXI jitter."""
import argparse
import json
from pathlib import Path
import random
import struct
import hashlib

from tools.c27.waits import Access, Command, compile_waits, check_branches

BEAT=64
DROWS=512
SROWS=384
SBASE=0x4000
DDR_BASE=0x40000000
# Each region below is fully initialized and compared, including untouched beats.
QOPS=("ld","ld","st","tc","vc","sc","net")


def footprint(op,a,b,n):
    if min(a,b)<0 or n<1:
        raise ValueError("negative address or nonpositive length")
    length=n*BEAT
    s=lambda x,l,w: Access("sram",SBASE+64*x,l,w)
    d=lambda x,l,w: Access("ddr",DDR_BASE+64*x,l,w)
    if op=="ld":
        if not (a+n<=DROWS and b+n<=SROWS):
            raise ValueError("MPU/region reject")
        return d(a,length,False),s(b,length,True)
    if op=="st":
        if not (a+n<=SROWS and b+n<=DROWS):
            raise ValueError("MPU/region reject")
        return s(a,length,False),d(b,length,True)
    if not (0<=a<SROWS and 0<=b<SROWS and n==1):
        raise ValueError("bad compute state extent")
    return s(a,64,False),s(b,64,True)


def effect(ddr,sram,op,a,b,n):
    if op=="ld":
        sram[b*64:(b+n)*64]=ddr[a*64:(a+n)*64]
    elif op=="st":
        ddr[b*64:(b+n)*64]=sram[a*64:(a+n)*64]
    else:
        v=bytes(sram[a*64:(a+1)*64])
        if op=="tc":
            # DOT4 signed INT8 x INT8, fixture coefficients in columns 16..31.
            p=struct.unpack("<64b",v)
            v=struct.pack("<16i",*(sum(p[4*r+j]*p[16+4*(r%4)+j] for j in range(4)) for r in range(16)))
        elif op=="vc":
            v=struct.pack("<16i",*(min(2147483647,x+17) for x in struct.unpack("<16i",v)))
        elif op=="sc":
            v=struct.pack("<16I",*(x^0xc2702702 for x in struct.unpack("<16I",v)))
        sram[b*64:(b+1)*64]=v


def commands(program):
    out=[]
    for i,(q,a,b,n) in enumerate(program):
        op=QOPS[q]
        out.append(Command(str(i),q,footprint(op,a,b,n)))
    return out


def startmem(seed):
    # Independent memories start at different values. Generate the same beat
    # patterns in SystemVerilog without relying on an RNG implementation.
    d=bytearray(b"".join(struct.pack("<16I", *((seed*1031+13*r+29*i)&0xffffffff
               for i in range(16))) for r in range(DROWS)))
    s=bytearray(b"".join(struct.pack("<16I", *((seed*661+19*r+71*i)&0xffffffff
               for i in range(16))) for r in range(SROWS)))
    return d,s


def run_reference(seed,program):
    d,s=startmem(seed)
    for q,a,b,n in program:
        effect(d,s,QOPS[q],a,b,n)
    return d,s


def execute(seed,program):
    model=random.Random(seed^0x27fa)
    code=compile_waits(commands(program))
    d,s=startmem(seed)
    issued=[0]*7
    retired=[0]*7
    pending=list(range(len(program)))
    live={}
    order=[]
    epoch=2
    when={}
    tick=0
    while pending or live:
        for q,active in sorted(list(live.items()),key=lambda p:p[1][0]):
            done,k=active
            if done>tick:
                continue
            _,a,b,n=program[k]
            effect(d,s,QOPS[q],a,b,n)
            retired[q]+=1
            order.append((epoch,q,retired[q]))
            del live[q]
        # Queue posting honors the hardware depth and accrued Fence masks.
        while pending:
            idx=pending[0]
            c=code[idx]
            q=c.queue
            if issued[q]-retired[q]>=8 or any(c.fence>>i&1 and issued[i]!=retired[i] for i in range(7)):
                break
            when[idx]=tuple((i,issued[i]-p+1) for i,p in c.waits)
            assert all(w>=1 for _,w in when[idx])
            pending.pop(0)
            issued[q]+=1
        for k,c in enumerate(code):
            q=c.queue
            if q not in live and c.ticket==retired[q]+1 and k in when:
                if all(retired[i]>=n for i,n in when[k]):
                    live[q]=tick+model.randrange(1,34),k
        tick+=1
        if tick>100000:
            raise ValueError("stalled schedule")
    return d,s,order,tick


def generate(seed,rtl):
    r=random.Random(2700+seed)
    program=[]
    for _ in range(r.randrange(3,9) if rtl else r.randrange(16,35)):
        q=r.randrange(3 if rtl else 7)
        n=r.randrange(1,5) if q<3 else 1
        # Reuse forty hot lines so RAW/WAR/WAW edges are exercised.
        a=r.randrange(40)
        b=r.randrange(40)
        program.append((q,a,b,n))
    return program


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    results=[]
    fence_count=0
    balanced_count=0
    for seed in range(320):
        rtl=seed<48
        program=generate(seed,rtl)
        branch=None
        if 48<=seed<112:
            # Both arms emit one NET command. The joined trace uses hot
            # lines only and has the same ticket encoding on either path.
            arms=([(6,60,61,1)],[(6,62,63,1)])
            suffix=[Command("join."+c.name,c.queue,c.accesses) for c in commands(program)]
            check_branches([commands(arm) for arm in arms],suffix)
            branch=random.Random(0x27b+seed).randrange(2)
            program=arms[branch]+program
            balanced_count+=1
        ref1,ref2=run_reference(seed,program)
        d,s,events,ticks=execute(seed,program)
        if d!=ref1 or s!=ref2:
            raise AssertionError(f"memory mismatch {seed}")
        fence_count+=sum(bool(c.fence) for c in compile_waits(commands(program)))
        results.append(dict(seed=seed,rtl_subset=rtl,commands=program,completion=events,ticks=ticks,branch=branch,
                            sha256=hashlib.sha256(d+s).hexdigest()))
        if rtl:
            target=a.out/f"rtl/{seed}"
            target.mkdir(parents=True,exist_ok=True)
            vq=compile_waits(commands(program))
            commands_text=[]
            for fields,entry in zip(program,vq):
                if entry.fence:
                    raise AssertionError("TMA-only RTL subset should not require a fence")
                dep_mask=(1<<len(entry.waits))-1
                dep_queues=sum(q<<(3*i) for i,(q,_) in enumerate(entry.waits))
                distances=tuple(n for _,n in entry.waits)+(0,)*(3-len(entry.waits))
                commands_text.append(" ".join(map(str,(*fields,dep_mask,dep_queues,*distances))))
            (target/"program.txt").write_text(f"{seed} {len(program)}\n"+"\n".join(commands_text)+"\n")
            for name,blob in (("ddr",ref1),("sram",ref2)):
                (target/f"{name}.hex").write_text("".join(blob[i:i+64][::-1].hex()+"\n" for i in range(0,len(blob),64)))
    for seed in range(32):
        try:
            commands([(seed%2,DROWS-2,0,3)])
        except ValueError:
            pass
        else:
            raise AssertionError("invalid MPU program was accepted")
    for seed in range(16):
        b=Command("last",seed%7,())
        try:
            check_branches([[b],[]])
        except ValueError:
            pass
        else:
            raise AssertionError("branch imbalance was accepted")
    (a.out/"programs.json").write_text(json.dumps(results,separators=(",",":"))+"\n")
    print(f"C27_TILE_MODEL_PASS legal=320 mpu_rejected=32 branch_rejected=16 balanced_branches={balanced_count} fences={fence_count}")


if __name__=="__main__":
    main()
