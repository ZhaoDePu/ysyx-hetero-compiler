"""Integer-cycle Gen2 action scheduler and full-model sensitivity trace.

Stage 0 provides independent engine interfaces. The Waves 4+ adapter latency,
memory service, and host overlap are parameters, so full-model cycles are estimates.
"""
import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path

from tools.c24.attention import table

QUEUES=("LD0","LD1","ST","TC","VC","SC","NET")
DEPTH=8
BANK=1<<19
BOND=4*BANK
BYTES_PER_BEAT=64
READ_IDS=32
ARGV_ISSUE=594  # one prefix replay record delta measured on C25 fixture
VC_FIRST=8

@dataclass(frozen=True)
class Access:
    addr:int
    length:int
    write:bool
    side:bool=False
    @property
    def group(self):
        if (self.length<=0 or self.addr<0x4000 or self.addr+self.length>BOND or
           self.addr//BANK!=(self.addr+self.length-1)//BANK):
            raise ValueError("access spans or aliases a bank group or TCM")
        if self.addr % (16 if self.side else 64) or self.length % (16 if self.side else 64):
            raise ValueError("bad Bond alignment")
        if self.side and self.addr//BANK!=3:
            raise ValueError("SC must use group 3")
        return self.addr//BANK

@dataclass(frozen=True)
class Job:
    name:str
    queue:str
    work:int
    deps:tuple=()
    uses:tuple=()
    engine:int=0
    dma_addr:int=0
    dma_bytes:int=0

def conflict(a,b):
    return (a.write or b.write) and a.addr<b.addr+b.length and b.addr<a.addr+a.length

def sc_service(main_busy, max_bypass=7):
    """Model request/response stages and bounded SC bypass on a contended beat."""
    if main_busy<0 or max_bypass<1:
        raise ValueError("invalid side-port inputs")
    return min(main_busy,max_bypass)+2

def schedule(jobs,dispatch=ARGV_ISSUE,serialize=False):
    done={}
    chains={}
    history={q:[] for q in QUEUES}
    available={}
    records=[]
    posted=0
    access_map={}
    for j in jobs:
        if j.queue not in history or j.name in done or j.work<0 or not set(j.deps)<=done.keys() or len(j.deps)>3:
            raise ValueError(f"invalid queue, duplicate label or future wait: {j.name}")
        fifo=history[j.queue]
        ordered=set(j.deps)
        if fifo:
            ordered.add(fifo[-1])
        chain=set(ordered)
        for ancestor in ordered:
            chain.update(chains[ancestor])
        chains[j.name]=chain
        if j.dma_bytes and (j.queue not in ("LD0","LD1","ST") or j.dma_addr&63 or j.dma_bytes&63 or
                            not 0<=j.dma_addr<j.dma_addr+j.dma_bytes<=1<<48):
            raise ValueError("bad DMA descriptor")
        ports=set()
        for a in j.uses:
            if a.side != (j.queue=="SC"):
                raise ValueError("invalid SC side-port owner")
            ports.add((a.group,a.write))
            for other,b in access_map.get(a.group,()):
                if other not in chain and conflict(a,b):
                    raise ValueError(f"missing dependency on shared row: {other} => {j.name}")
        for a in j.uses:
            access_map.setdefault(a.group,[]).append((j.name,a))
        posted+=dispatch
        if len(fifo)>=DEPTH:
            posted=max(posted,done[fifo[-DEPTH]])
        waits=set(j.deps)
        if fifo:
            waits.add(fifo[-1])
        if serialize and j.queue!="NET":
            waits.update(k for q in QUEUES[:-1] for k in history[q])
        # Same-type control queue issues in order. Paired TC targets carry explicit engine IDs.
        resources={("queue",j.queue,j.engine)}
        if j.queue!="SC":
            resources.update(("group",g,w) for g,w in ports)
        if j.dma_bytes:
            resources.add(("memory",j.engine))
        start=max([posted,*(done[k] for k in waits),*(available.get(r,0) for r in resources)])
        side=0
        if j.queue=="SC" and ports:
            side=sc_service(max(0,max(available.get(("group",g,w),0) for g,w in ports)-start))
        finish=start+j.work+side
        # The 32-bit ticket is a retirement signal, so a later result cannot retire earlier.
        retire=max(finish,done[fifo[-1]] if fifo else 0)
        for r in resources:
            available[r]=finish
        done[j.name]=retire
        fifo.append(j.name)
        records.append((j.name,j.queue,posted,start,finish,retire))
    return records

def projection_jobs(payload,kv_bytes,q_width,context,m,fold,dn,tile,bw,mhz,read_ids,groups=7,pv_costs=None):
    # Divide a layer into group-of-projections staging slots. Wave 4 packs an
    # engine command per macro projection, not one MMIO push per K group.
    machines=max(1,tile)
    per_payload=math.ceil(payload/machines/BYTES_PER_BEAT)*BYTES_PER_BEAT
    local=[0x80000,0x100000]
    physical=0x800000000
    wave=[]; prior=None; turnover=[None,None]
    tma_latency=math.ceil(mhz*.4)
    g32=groups==14
    if kv_bytes:
        rounded_kv=math.ceil(kv_bytes/machines/64)*64
        rounds=math.ceil(rounded_kv/64/read_ids)
        kv_dma=max(math.ceil(rounded_kv*mhhz(mhz)/(bw/machines)),rounds*tma_latency)+tma_latency
        wave.append(Job("kv-load","LD1",kv_dma,(),(Access(0x180000,64,True),),
                        0,physical+per_payload*8,rounded_kv))
    for ix in range(groups):
        slot=ix%2
        owner=local[slot]
        prefix=f"{ix}"
        amount=math.ceil(per_payload/groups/BYTES_PER_BEAT)*BYTES_PER_BEAT
        # End-to-end modeled for one tile, proportional aggregate DDR.
        dma=max(math.ceil(amount*mhhz(mhz)/(bw/machines)),math.ceil(amount/64),
                math.ceil(amount/64/read_ids)*tma_latency)+tma_latency
        ld=prefix+"-ld"
        tc=prefix+"-tc"
        vc=prefix+"-vc"
        st=prefix+"-st"
        dependencies=() if turnover[slot] is None else (turnover[slot],)
        wave.append(Job(ld,"LD0",dma,dependencies,(Access(owner,64,True),),0,
                        physical+ix*amount,amount))
        coefficients=amount/(.53125 if g32 else .547)
        tc_cycles=max(math.ceil(coefficients/(128*fold)),math.ceil(coefficients*m/((32 if g32 else 64)*16)))
        at_attention=bool(kv_bytes and ix==3)
        tc_deps=(ld,) if prior is None else (ld,prior)
        tc_access=(Access(owner,64,False),Access(owner+64,64,True))
        vc_access=(Access(owner+64,64,False),Access(owner+128,64,True))
        vc_cycles=VC_FIRST+math.ceil(m*1536/16)
        if at_attention:
            # QK uses the integer TC pair. The unqualified INT8-P path is
            # omitted; high-precision PV and its online normalization use VC.
            score_ops=q_width*context
            tc_cycles+=math.ceil(score_ops/(machines*128*fold))
            tc_deps+=("kv-load",)
            tc_access+=(Access(0x180000,64,False),)
            vc_access+=(Access(0x180000,64,False),)
            if pv_costs is None:
                vc_cycles+=math.ceil(m*(score_ops+3*context*q_width/128)/(machines*16))
        wave.append(Job(tc,"TC",tc_cycles,tc_deps,tc_access))
        if at_attention and pv_costs:
            pair, prep, fix, overlapped=pv_costs
            if overlapped:
                # Sixteen groups with alternating lifetimes. Repeated dispatch and
                # fence costs are modeled, with one macro per stage per chunk.
                start=tc
                active=[]
                completed=[tc,tc]
                for chunk in range(17):
                    if chunk<16:
                        idx=chunk%2
                        window=0x4000+idx*0x80000
                        p=f"{prefix}-pvpack-{chunk}"
                        wave.append(Job(p,"VC",math.ceil(prep/16),
                                        tuple(dict.fromkeys((start,completed[idx]))),
                                        (Access(window,64,True),Access(0x180000,64,False))))
                        t=f"{prefix}-pvtc-{chunk}"
                        output=0x184000+idx*64
                        wave.append(Job(t,"TC",math.ceil(pair/16),(p,),
                                        (Access(window,64,False),Access(output,64,True))))
                        active.append((t,output))
                        start=p
                    if chunk:
                        t,output=active[chunk-1]
                        last_fix=f"{prefix}-pvfix-{chunk-1}"
                        wave.append(Job(last_fix,"VC",math.ceil(fix/16),(t,),
                                        (Access(output,64,False),)))
                        completed[(chunk-1)%2]=last_fix
            else:
                p=f"{prefix}-pvpack"
                t=f"{prefix}-pvtc"
                last_fix=f"{prefix}-pvfix"
                wave.append(Job(p,"VC",prep,(tc,),(Access(0x4000,64,True),Access(0x180000,64,False))))
                wave.append(Job(t,"TC",pair,(p,),(Access(0x4000,64,False),Access(0x184000,64,True))))
                wave.append(Job(last_fix,"VC",fix,(t,),(Access(0x184000,64,False),)))
            wave.append(Job(vc,"VC",vc_cycles,(last_fix,),vc_access))
        else:
            wave.append(Job(vc,"VC",vc_cycles,(tc,),vc_access))
        wave.append(Job(st,"ST",tma_latency+2,(vc,),(Access(owner+128,64,False),),
                        0,physical+per_payload*2+64*ix,64))
        turnover[slot]=st
        prior=vc
    if dn:
        # Each row updates M times before DRAM writeback. Four lane-equivalent
        # passes for dot/mul/update/output, plus vector preprocessing.
        state_bytes=144*2**20//48
        cycle=math.ceil(state_bytes/(4*16*machines))*4*m+math.ceil(48*128*34/(16*machines))*m
        state_dma=max(math.ceil(state_bytes*mhhz(mhz)/bw), math.ceil(state_bytes/machines/64))
        wave.insert(1,Job("dn-load","LD1",state_dma+tma_latency,(),(Access(0x180000,64,True),),
                          0,physical+per_payload*8,math.ceil(state_bytes/machines/64)*64))
        wave.insert(2,Job("dn","VC",cycle+8,("dn-load",),(Access(0x180000,64,False),Access(0x180040,64,True)),1))
        wave.append(Job("dn-store","ST",state_dma+tma_latency,("dn",),(Access(0x180040,64,False),),
                        0,physical+per_payload*8+2**22,math.ceil(state_bytes/machines/64)*64))
    return wave

def mhhz(mhz):
    return int(mhz*1e6)

def full_model(model,bytes_,tile,mhz,bw,m,fmt,context,read_ids,pv_costs=None, layers_override=None, head_fraction=.15):
    model_layers={"q05":24,"q15":28,"q27":64}[model]
    if layers_override is not None:
        if not 1 <= layers_override <= model_layers:
            raise ValueError("invalid model depth")
        model_layers=layers_override
    if not 0 < head_fraction < 1:
        raise ValueError("invalid head fraction")
    fmt_groups=14 if fmt==2 else 7
    fold=2 if m<=8 else 1
    wall=0
    results=[]
    dn_exposed=0
    for layer in range(model_layers+1):
        fraction=head_fraction if layer==model_layers else (1-head_fraction)/model_layers
        recurrent=model=="q27" and layer<64 and layer%4!=3
        kv_bytes=(context*(2*4*256+8*4) if model=="q27" else
                  context*(528 if model=="q15" else 272))
        weight_bytes=round(bytes_*fraction)
        q_width={"q05":896,"q15":1536,"q27":24*256}[model]
        if pv_costs and model=="q27":
            kv_bytes += math.ceil(context/128)*4*256*2  # four KV heads, s16 Vsum per group
        layer_kv=0 if recurrent or layer==model_layers else kv_bytes
        jobs=projection_jobs(weight_bytes,layer_kv,q_width,context,m,fold,
                             recurrent,tile,bw,mhz,read_ids,fmt_groups,pv_costs)
        trace=schedule(jobs)
        end=max(t[-1] for t in trace)
        if recurrent:
            same=[Job(j.name,j.queue,8 if j.name=="dn" else j.work,j.deps,j.uses,j.engine,j.dma_addr,j.dma_bytes)
                  for j in jobs]
            dn_exposed+=end-max(t[-1] for t in schedule(same))
        for name,q,issue,start,finish,retire in trace:
            results.append(dict(model=model,fmt=fmt,tiles=tile,mhz=mhz,bw_GB_s=bw/1e9,m=m,context=context,layer=layer,
                                read_ids=read_ids,name=name,queue=q,issue_cycle=wall+issue,start_cycle=wall+start,
                                end_cycle=wall+finish,retire_cycle=wall+retire))
        wall+=end
    return wall,dn_exposed,results

def verify():
    a=Access(0x80000,64,True)
    b=Access(0x80000,64,False)
    first=Job("load","LD0",10,(),(a,))
    next_=Job("consume","TC",5,("load",),(b,))
    assert schedule([first,next_],0)[-1][-1]==15
    a0=Job("first-tc","TC",10,(),(a,),engine=0)
    b1=Job("second-tc","TC",1,(),(b,),engine=1)
    assert schedule([a0,b1],0)[-1][-1]==11
    for bad in (Job("x","TC",1,(),(b,)),Job("y","TC",1,("unissued",),()),
                Job("z","SC",1,(),(Access(0x80000,16,False,True),))):
        try: schedule([first,bad],0)
        except ValueError: pass
        else: raise AssertionError(bad)
    assert sc_service(100)==9
    bulk=Job("bulk","LD0",400,uses=(Access(0x180000,64,True),))
    side=Job("side","SC",1,uses=(Access(0x180040,16,True,True),))
    assert schedule([bulk,side],0)[-1][-1]==10
    try: schedule([Job("outside","LD0",1,dma_addr=(1<<48)-64,dma_bytes=128)])
    except ValueError: pass
    else: raise AssertionError("48-bit wrap")
    # Direct proof of the eight-ticket in-flight bound with near-zero dispatch.
    trace=schedule([Job(str(i),"LD0",50) for i in range(10)],dispatch=0)
    assert trace[8][2]==50 and trace[9][2]==100

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("materials",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    verify()
    args.out.mkdir(parents=True,exist_ok=True)
    shape={(q,f):json.loads((args.materials/f"{q}-{f}.json").read_text())
           for q in ("q05","q15") for f in (1,2)}
    spec={}
    for q in ("q05","q15"):
        for f in (1,2):
            stem="spec" if q=="q15" else "spec-q05"
            with (args.materials.parent/f"{stem}-{f}.csv").open() as stream:
                spec[q,f]=list(csv.DictReader(stream))
    rows=[]
    traces=[]
    for model,tile,mhz,bw,ctx in (
        ("q05",1,200,10e9,128),("q05",1,200,12e9,128),("q15",1,200,10e9,128),("q15",1,200,12e9,128),
        ("q27",4,501,109.2e9,32768),("q27",4,705,109.2e9,32768),
        ("q27",8,501,163.8e9,32768),("q27",8,705,163.8e9,32768),
    ):
        for f in (1,2):
            weights=(15_004_268_288 if f==1 else 14_450_000_000) if model=="q27" else shape[model,f]["bytes"]
            for m in ((1,4,8) if model=="q27" else (1,4)):
                sustained=math.ceil((bw/tile)*.4e-6/64)
                for transport,ids in (("Stage0-single-beat",READ_IDS),("bandwidth-target",max(READ_IDS,sustained))):
                    cycles,dn,trace=full_model(model,weights,tile,mhz,bw,m,f,ctx,ids)
                    traces.extend(trace)
                    if m==1:
                        bt,ta,source=0,1.,"native"
                    elif model in ("q05","q15"):
                        rr=spec[model,f]
                        rounds=sum(int(r["rounds"]) for r in rr)
                        bt=sum(int(r["draft_weight_bytes"]) for r in rr)/rounds
                        ta=sum(int(r["delivered"]) for r in rr)/rounds
                        source="measured CPU greedy proxy, DDR draft lower bound"
                    else:
                        bt,ta,source=0,2.25 if m==4 else 3.5,"assumed MTP tau; draft-head overhead pending"
                    effective_draft_bw=min(bw,ids*64*tile/.4e-6)
                    total=cycles/mhhz(mhz)+bt/effective_draft_bw
                    rows.append(dict(model=model,tiles=tile,mhz=mhz,bw_GB_s=bw/1e9,context=ctx,fmt=f,m=m,
                                     read_ids=ids,transport=transport,model_cycles=cycles,tau=ta,tau_source=source,wall_ms=total*1e3,tok_s=ta/total,
                                     draft_B_per_round=bt,dn_exposed_pct=100*dn/cycles,weight_bytes=weights))
    table(args.out/"gen2-performance.csv",rows)
    table(args.out/"gen2-tile-trace.csv",traces)

if __name__=="__main__":
    main()
