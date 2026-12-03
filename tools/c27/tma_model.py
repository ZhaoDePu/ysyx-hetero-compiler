"""Z15 true bandwidth envelopes, full and shortlist native MTP."""
import argparse
import csv
import json
from pathlib import Path
import math
import re

from tools.c26.ledger import dims, tc_projection

FREQ=200e6
POOL=1536*2**20
WORK=128*2**20


def measure(path):
    res={}
    pattern=r"mode=(\d+) total=(\d+) ar=(\d+) ar_first=(\d+) ar_last=(\d+) aw=(\d+) aw_first=(\d+) aw_last=(\d+)"
    for mode,total,ar,af,al,aw,wf,wl in re.findall(pattern,path.read_text()):
        mode,n,r,f,l,w,fw,lw=map(int,(mode,total,ar,af,al,aw,wf,wl))
        beats=r or w
        res[mode]=dict(mode=mode,beats=beats,total_cycles=n,first_req=f if r else fw,
                       last_req=l if r else lw,end_to_end_GB_s=beats*64*FREQ/n/1e9,
                       payload_GB_s=beats*64*FREQ/((l-f if r else lw-fw)+80+1)/1e9)
    if len(res)!=3:
        raise ValueError("missing frozen three TMA modes")
    return res


def stat_inputs(archive,source,size,f):
    base=source/"eval"/size/f"mtp-f{f}"
    cut=archive/"shortlist"/size/f"f{f}"
    out={}
    for variant,folder in (("full",base),("shortlist32k",cut)):
        for k in range(1,5):
            rec=[json.loads(x.read_text()) for x in folder.glob(f"*-k{k}.json")]
            if len(rec)!=3:
                raise ValueError(f"incomplete MTP results {size} {f} {variant} K={k}")
            rounds=sum(r["rounds"] for r in rec)
            count=sum(len(r["generated"]) if "generated" in r else r["matched"] for r in rec)
            rerun=sum(sum(x+1 for x in r["prefix"] if x<k) if "prefix" in r else r["replay_tokens"] for r in rec)
            out[variant,k]=dict(rounds=rounds,tokens=count,tau=count/rounds,replay=rerun/rounds,
                                hit=sum(r.get("full_head_hit",0) for r in rec),
                                draft_steps=sum(r.get("draft_proposals",0) for r in rec),
                                target_hit=sum(r.get("target_head_hit",0) for r in rec),
                                verified=sum(r.get("verified_positions",0) for r in rec))
    return out


def weight_extent(m):
    return m["end"]-m["packed"]


def costs(meta,kind,ctx,m):
    matrices=meta["matrices"]
    payload=[]
    if kind.startswith("Q35"):
        c=meta["config"]
        dn,att,ssm,conv,record=dims(c)
        stride=math.ceil(record/64)*64
        stage=(ssm+conv)//dn
        heads=c["num_attention_heads"]
        width=c["head_dim"]*heads
        state_cells=c["linear_num_value_heads"]*c["linear_key_head_dim"]*c["linear_value_head_dim"]
        inter=c["intermediate_size"]
        nodes=c["layer_types"]
        head=matrices["model.language_model.embed_tokens.weight"]
        groups=[[v for n,v in matrices.items() if n.startswith(f"model.language_model.layers.{i}.")] for i in range(len(nodes))]
    else:
        layers,h,i,record,heads=(24,896,4864,272,14) if kind=="Q25-0.5B" else (28,1536,8960,528,12)
        nodes=["full_attention"]*layers
        stride=math.ceil(record/64)*64
        stage=0
        width,inter=h,i
        head=matrices["embedding/lm_head"]
        groups=[[v for n,v in matrices.items() if n.startswith(f"{idx}.")] for idx in range(layers)]
    for node,group in zip(nodes,groups):
        tc=sum(tc_projection(v,m) for v in group)
        reads=sum(weight_extent(v) for v in group)
        vc=8+m*inter//16
        if node=="linear_attention":
            reads+=stage
            writes=stage
            vc+=math.ceil(4*state_cells*m/16)
        else:
            reads+=ctx*stride
            writes=m*stride
            qk=m*width*ctx
            tc+=math.ceil(qk/1024)
            vc+=math.ceil(qk/16)+math.ceil(m*ctx*heads/16)*3
        payload.append((reads,writes,tc,vc))
    payload.append((weight_extent(head),0,tc_projection(head,m),8))
    return payload,head,stride,width


def draft_cost(meta,head,stride,width,ctx,k,tau,short_bytes):
    if not k:
        return []
    part=[v for name,v in meta["matrices"].items() if name.startswith("mtp.")]
    bytes_=meta["payload"]["mtp"]
    terms=ctx*width
    pv=(math.ceil(terms/16)+math.ceil(ctx*meta["config"]["num_attention_heads"]/16)*3)
    tc=sum(tc_projection(x,1) for x in part)+math.ceil(terms/1024)
    n=32768 if short_bytes else head["rows"]
    read_head=short_bytes or weight_extent(head)
    # Preserve a separate no-logit repair for committed MTP KV rebuilt
    # from verified target hidden states. Weight cache reuse is optional.
    active=(bytes_+ctx*stride+read_head,stride,tc+tc_projection({**head,"rows":n},1),pv)
    repair=(bytes_+ctx*stride,stride,tc,pv)
    return [active]*k+[tuple(math.ceil(tau*x) for x in repair)]


def wall(tasks,read_gb,write_gb):
    traffic=[math.ceil(r*FREQ/(1e9*read_gb))+math.ceil(w*FREQ/(1e9*write_gb)) for r,w,_,_ in tasks]
    # Aggregate read/write service time before overlap to avoid double
    # counting physical HP bandwidth. TC and VC can overlap this interval.
    lo=sum(max(i,t,v) for i,(_,_,t,v) in zip(traffic,tasks))
    hi=sum(i+t+v for i,(_,_,t,v) in zip(traffic,tasks))
    return lo,hi


def csvout(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("c25",type=Path)
    p.add_argument("c26",type=Path)
    a=p.parse_args()
    d=a.archive
    res=measure(d/"tma-measured.log")
    scenarios=[
        ("A_v1_descriptor",res[1]["end_to_end_GB_s"],res[2]["end_to_end_GB_s"],"frozen VQ+TMA, 384 read / 192 write beats"),
        ("A_v1_payload",res[1]["payload_GB_s"],res[2]["payload_GB_s"],"frozen payload-phase envelope"),
        ("B_v2_hp_85",8.16,8.16,"hypothetical sharing the same physical HP budget"),
        ("B_v2_hp_100",9.60,9.60,"pure-read physical HP limit, aggregate budget"),
        ("C_v2_ideal_10",10.0,10.0,"historical ideal comparator, exceeds pure-read ceiling"),
        ("C_v2_ideal_12",12.0,12.0,"historical ideal comparator, exceeds pure-read ceiling")]
    results=[]
    stats=[]
    for model in ("Q25-0.5B","Q25-1.5B","Q35-0.8B","Q35-2B"):
        q35=model.startswith("Q35")
        size=model.split("-",1)[1]
        for f in (1,2):
            if q35:
                root=a.c26/"models"/size
                meta=json.loads((root/f"f{f}.json").read_text())
                meta["config"]=json.loads((root/"inventory.json").read_text())["config"]
                stats_map=stat_inputs(d,a.c26,size,f)
                short=json.loads((d/"shortlist"/size/f"f{f}"/"shortlist.json").read_text())["bytes"]
                for (var,k),v in stats_map.items():
                    stats.append(dict(model=model,fmt=f,head=var,k=k,head_bytes=short if var=="shortlist32k" else
                                      weight_extent(meta["matrices"]["model.language_model.embed_tokens.weight"]),**v))
            else:
                meta=json.loads((a.c25/"model-cache"/f"q{5 if size=='0.5B' else 15:02d}-{f}.json").read_text())
                stats_map={}
                short=0
            for ctx in (128,2048,8192,32768):
                base,_,_,_=costs(meta,model,ctx,1)
                for scenario,rb,wb,source in scenarios:
                    bb_lo,bb_hi=wall(base,rb,wb)
                    for variant,k in [("native",0),*stats_map]:
                        obs=stats_map.get((variant,k),dict(tau=1.,replay=0.))
                        main,head,stride,width=costs(meta,model,ctx,k+1)
                        dr=draft_cost(meta,head,stride,width,ctx,k,obs["tau"],short if variant=="shortlist32k" else 0)
                        lo,hi=wall(main+dr,rb,wb)
                        lo+=math.ceil(bb_lo*obs["replay"])
                        hi+=math.ceil(bb_hi*obs["replay"])
                        read=sum(r for r,_,_,_ in main)+sum(r for r,_,_,_ in dr)
                        write=sum(w for _,w,_,_ in main)+sum(w for _,w,_,_ in dr)
                        read+=math.ceil(sum(r for r,_,_,_ in base)*obs["replay"])
                        write+=math.ceil(sum(w for _,w,_,_ in base)*obs["replay"])
                        draft_bytes=sum(r+w for r,w,_,_ in dr)
                        if q35:
                            _,att,ssm,conv,_=dims(meta["config"])
                            fit=(meta["bytes"]+(short if variant=="shortlist32k" else 0)
                                 -(meta["payload"]["mtp"] if not k else 0)+(ssm+conv)*(1+bool(k))
                                 +(ctx+(k+1 if k else 0))*(att+bool(k))*stride+WORK)<=POOL
                        else:
                            fit=(meta["bytes"]+WORK+ctx*stride*(24 if size=="0.5B" else 28))<=POOL
                        results.append(dict(scenario=scenario,model=model,fmt=f,ctx=ctx,head=variant,k=k,
                             read_GB_s=rb,write_GB_s=wb,tau=obs["tau"],fit=fit,
                             read_bytes=read,write_bytes=write,draft_bytes=draft_bytes,
                             draft_pct=100*draft_bytes/(read+write),rerun_tokens=obs["replay"],
                             optimistic_cycles=lo,serial_cycles=hi,lo_tps=obs["tau"]*FREQ/hi,
                             hi_tps=obs["tau"]*FREQ/lo,native_lo_tps=FREQ/bb_hi,native_hi_tps=FREQ/bb_lo,evidence=source))
    csvout(d/"tma-v1-rtl.csv",list(res.values()))
    csvout(d/"mtp-statistics.csv",stats)
    csvout(d/"z15-truth.csv",results)


if __name__=="__main__":
    main()
