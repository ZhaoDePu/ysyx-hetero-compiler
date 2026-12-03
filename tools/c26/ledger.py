"""Memory accounting and calibrated-resource analytical model, with actual packed bytes."""
import argparse
import csv
import json
import math
from pathlib import Path
from sim.gen2_cycle_sim import full_model

MIB=2**20
POOL=1536*MIB
CLOCK=200e6


def write(path, rows):
    with path.open("w",newline="") as f:
        cw=csv.DictWriter(f,list(rows[0]))
        cw.writeheader()
        cw.writerows(rows)


def dims(c):
    linear=c["layer_types"].count("linear_attention")
    attention=c["layer_types"].count("full_attention")
    dk,dv=c["linear_key_head_dim"],c["linear_value_head_dim"]
    n=c["linear_num_value_heads"]
    cdim=2*c["linear_num_key_heads"]*dk+n*dv
    ssm=linear*n*dk*dv*4
    conv=linear*cdim*(c["linear_conv_kernel_dim"]-1)*4
    record=2*c["num_key_value_heads"]*(c["head_dim"]+4)
    return linear,attention,ssm,conv,record


def tc_projection(record,m):
    # Gen2 Wave 1 pair: G/(4F) DOT4 panels followed by scale drain.
    n,k,g=record["rows"],record["columns"],record["group"]
    return math.ceil(n/32)*math.ceil(k/g)*(g//8+10+m)


def pipeline(c,meta,ctx,m,k,bw):
    linear,attention,ssm,conv,record=dims(c)
    rec=math.ceil(record/64)*64
    def group(which):
        return [t for key,t in meta["matrices"].items() if key.startswith(which)]
    ordered=[]
    for i,typ in enumerate(c["layer_types"]):
        ls=group(f"model.language_model.layers.{i}.")
        wb=sum(r["end"]-r["packed"] for r in ls)
        tc=sum(tc_projection(r,m) for r in ls)
        # Full attention uses high precision VC PV; output gate is counted separately.
        if typ=="full_attention":
            op=m*ctx*c["head_dim"]*c["num_attention_heads"]
            tc+=math.ceil(op/1024)
            vc=math.ceil(op/16)+math.ceil(m*ctx*c["num_attention_heads"]/16)*3
            traffic=(ctx+m)*rec
        else:
            cells=c["linear_num_value_heads"]*c["linear_key_head_dim"]*c["linear_value_head_dim"]
            vc=math.ceil(4*cells*m/16)
            # One load and write of each state row on speculative append/commit.
            traffic=2*(ssm+conv)//linear
        ordered.append((wb+traffic,tc,vc+8+m*c["intermediate_size"]//16))
    head=meta["matrices"]["model.language_model.embed_tokens.weight"]
    head_bytes=head["end"]-head["packed"]
    ordered.append((head_bytes,tc_projection(head,m),8))
    # When K>0 the next prediction consumes the previous result. The same tied
    # LM head does not fit in SRAM and its bytes must be charged K more times.
    draft_buf=meta["payload"]["mtp"]
    for _ in range(k):
        mt=group("mtp.")
        op=ctx*c["head_dim"]*c["num_attention_heads"]
        mtc=sum(tc_projection(r,1) for r in mt)+tc_projection(head,1)+math.ceil(op/1024)
        mvc=math.ceil(op/16)+math.ceil(ctx*c["num_attention_heads"]/16)*3
        ordered.append((draft_buf+head_bytes+(ctx+1)*rec,mtc,mvc+8))
    dd=[math.ceil(bytes_*CLOCK/bw) for bytes_,_,_ in ordered]
    # Lower envelope overlaps independent engines and next prefetch; the upper
    # envelope carries all engine and memory time. No board bandwidth claim.
    lower=sum(max(d,t,v) for d,(_,t,v) in zip(dd,ordered))
    upper=sum(d+t+v for d,(_,t,v) in zip(dd,ordered))
    return lower,upper,sum(r[0] for r in ordered),sum(r[1] for r in ordered),sum(r[2] for r in ordered),head_bytes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("c25",type=Path)
    a=p.parse_args()
    memory=[]
    rates=[]
    spec=[]
    for size in ("0.8B","2B"):
        root=a.archive/"models"/size
        inv=json.loads((root/"inventory.json").read_text())
        c=inv["config"]
        linear,att,ssm,conv,record=dims(c)
        stride=math.ceil(record/64)*64
        for f in (1,2):
            m=json.loads((root/f"f{f}.json").read_text())
            d=a.archive/"eval"/size/f"mtp-f{f}"
            results={}
            for k in range(1,5):
                found=[]
                for raw in sorted(d.glob(f"*-k{k}.json")):
                    r=json.loads(raw.read_text())
                    spec.append(dict(size=size,fmt=f,k=k,prompt=raw.stem.rsplit("-",1)[0],tau=r["tau"],
                           matched=r["matched"],tokens=r["tokens"],rounds=r["rounds"],rejected_rounds=r["rejected_rounds"]))
                    found.append(r)
                if len(found)==3:
                    total=sum(r["rounds"] for r in found)
                    results[k]=(sum(r["tokens"] for r in found)/total,
                                sum(j+1 for r in found for j in r["prefix"] if j<k)/total)
            for ctx in (128,2048,8192,32768):
                for k in range(5):
                    state=ssm+conv
                    shadow=state if k else 0
                    kv_guard=k+1 if k else 0
                    full_kv=(att+int(k>0))*stride*(ctx+kv_guard)
                    weights=m["bytes"] if k else m["bytes"]-m["payload"]["mtp"]
                    peak=weights+state+shadow+full_kv+128*MIB
                    memory.append(dict(model=size,fmt=f,k=k,ctx=ctx,pack_bytes=weights,
                                       fp32_dn_bytes=ssm,conv_bytes=conv,shadow_bytes=shadow,
                                       kv8_dense_record=record,kv_stride=stride,kv_guard_tokens=kv_guard,kv_bytes=full_kv,workspace=128*MIB,
                                       total=peak,remain_mib=(POOL-peak)/MIB,fit=peak<=POOL))
                    for bw in (10e9,12e9):
                        lo,hi,traffic,tc,vc,hb=pipeline(c,m,ctx,k+1,k,bw)
                        tau,replay=results.get(k,(None,None)) if k else (1.,0.)
                        baseline_lo,baseline_hi,*_=pipeline(c,m,ctx,1,0,bw)
                        restored_lo=lo+math.ceil(baseline_lo*replay) if replay is not None else 0
                        restored_hi=hi+math.ceil(baseline_hi*replay) if replay is not None else 0
                        draft_bytes=k*(m["payload"]["mtp"]+hb+(ctx+1)*stride)
                        rates.append(dict(model=size,fmt=f,ctx=ctx,k=k,bw_GB_s=bw/1e9,
                                          fit=peak<=POOL,tau=tau,low_cycles=lo,high_cycles=hi,replayed_tokens_per_round=replay,
                                          tc_cycles=tc,vc_cycles=vc,transfer_bytes=traffic,
                                          mtp_incremental_head_bytes=hb*k,mtp_traffic_bytes=draft_bytes,
                                          mtp_traffic_pct=100*draft_bytes/traffic,
                                          low_tps=tau*CLOCK/hi if tau else "",high_tps=tau*CLOCK/lo if tau else "",
                                          restore_low_tps=tau*CLOCK/restored_hi if tau else "",
                                          restore_high_tps=tau*CLOCK/restored_lo if tau else "",
                                          evidence="Q35 shape+pack, CPU tau; restore envelope excludes draft KV repair"))
    for name, tag, layers,g in (("0.5B","q05",24,272),("1.5B","q15",28,528)):
        for fmt in (1,2):
            m=json.loads((a.c25/"model-cache"/f"{tag}-{fmt}.json").read_text())
            for ctx in (128,2048,8192,32768):
                for bw in (10e9,12e9):
                    cycles,_,_=full_model(tag,m["bytes"],1,200,bw,1,fmt,ctx,math.ceil(bw*.4e-6/64))
                    peak=m["bytes"]+layers*g*ctx+128*MIB
                    rates.append(dict(model=f"Q25-{name}",fmt=fmt,ctx=ctx,k=0,bw_GB_s=bw/1e9,fit=peak<=POOL,tau=1.0,
                                      low_cycles=cycles,high_cycles=cycles,replayed_tokens_per_round=0,tc_cycles="",vc_cycles="",transfer_bytes="",
                                      mtp_incremental_head_bytes=0,mtp_traffic_bytes=0,mtp_traffic_pct=0,low_tps=CLOCK/cycles,high_tps=CLOCK/cycles,
                                      restore_low_tps=CLOCK/cycles,restore_high_tps=CLOCK/cycles,
                                      evidence="C25 macro scheduler baseline, context extrapolation"))
    write(a.archive/"memory.csv",memory)
    write(a.archive/"cycles.csv",rates)
    if spec:
        write(a.archive/"mtp.csv",spec)


if __name__=="__main__":
    main()
