"""Fit decode projections to Step 21 target timings and measured P5-M1 draft macros."""
import argparse
import csv
import json
from pathlib import Path
import re

from tools.c48a.pack import WIDTHS

CLOCK = 166.665001
STATE = 18*(16*128*128*4+6144*3*4)
BASE = {
    "0.8B": (39.2150899156,50.5376170729,83.4372178716),
    "2B": (83.2912604129,94.3617910517,120.865375929),
}
POOL = {"0.8B":(485482496,536870912),"2B":(1116254208,1610612736)}
HOST_PER_PASS = .5
DERIVE_KV_TAIL = .25
MVQ_CONTROL = .10
WR_BYTES_PER_MS = 3_200_000


def cycle(path):
    text=path.read_text()
    row=re.search(r"^PASS C44_TILE cycles=(\d+) hidden_bytes=(\d+) shadow_bytes=(\d+) AW=(\d+) B=(\d+)",text,re.M)
    valid=re.search(r"ERROR_CODE=0 protocol_errors=0",text)
    if not row or not valid:
        raise ValueError(f"missing or faulty FPGA witness: {path}")
    return tuple(map(int,row.groups()))


def profile(root,model):
    image=json.loads((root/f"{model}-img"/"image.json").read_bytes())
    body=sum(image["body_files"].values())
    pure=sum(cycle(root/"rtl/results"/f"{model}-{key}.log")[0]
        for key in ("fc","layers.0.self_attn.k_proj","layers.0.self_attn.v_proj"))
    catchup=pure/(CLOCK*1000)+DERIVE_KV_TAIL
    rows={}
    for width in WIDTHS:
        extent=image["heads"][str(width)]["head_bytes"]
        if width==WIDTHS[-1]:
            known=rows[32768]["rtl_cycles"]-rows[32768]["head_rtl_cycles"]
            # Project target-shaped tied head from all three measured draft heads.
            slope=(rows[32768]["head_rtl_cycles"]-rows[8192]["head_rtl_cycles"])/(32768-8192)
            c=round(known+rows[8192]["head_rtl_cycles"]+(width-8192)*slope)
            head=None
        else:
            c, hidden, kv, aw, b=cycle(root/f"rtl-layer-{model}-{width}.log")
            assert (hidden,kv,aw,b)==(4096 if model=="0.8B" else 8192,1088,1,1)
            head=cycle(root/"rtl/results"/f"{model}-head-{width}.log")[0]
        pool, capacity = POOL[model]
        reserved_draft_kv=2*2048*1088+4096*3
        head_alloc=0 if width==WIDTHS[-1] else extent
        rows[width]={"model":model,"width":width,"body_bytes":body,"head_bytes":extent,
                     "bytes":body+extent,"source":"estimated_full_vocab" if head is None else "P5_RTL_host_prepacked_ctx1",
                     "rtl_cycles":c,"head_rtl_cycles":head,"pl_ms":c/(CLOCK*1000),
                     "draft_ms_projection":c/(CLOCK*1000)+HOST_PER_PASS,"kv_catchup_ms_projection":catchup,
                     "pool_m2_margin":capacity-pool-reserved_draft_kv-head_alloc-STATE,
                     "pool_m4_margin":capacity-pool-reserved_draft_kv-head_alloc-3*STATE}
    return rows


def estimate(e,model,draft,catchup,m3):
    t1,t2,t4=BASE[model]
    t3={"low":t2,"mid":(t2+t4)/2,"high":t4}[m3]
    time=(0,t1,t2,t3,t4)
    requests=sum(x["m"]-1 for x in e)
    # Slot-zero canonical KV may be reused. Additional kept slots use true
    # predecessor hidden states to rebuild K/V; a one-slot tail also warms KV.
    fill=sum(max(0,x["prefix"]-(x["m"]>1)) for x in e)
    verify=sum(time[x["m"]] for x in e)
    replay=sum(time[x["prefix"]] for x in e if x["prefix"]<x["m"])
    copy=sum((x["m"]-1)*STATE for x in e)/WR_BYTES_PER_MS
    extra=requests*draft+fill*catchup
    control=len(e)*MVQ_CONTROL
    return (verify+replay+extra,verify+extra+control+copy,
            verify+extra+control,verify,replay,copy,requests,fill)


def rows_for(model,profiles,traces):
    rows=[]
    for width,pr in profiles.items():
        for batch in (2,3,4):
            for workload in ("chat","bubble","multilingual","all"):
                cases=[t for t in traces if t["case"]!="bubble-minimal" and (workload=="all" or
                    workload=="chat" and t["group"]=="chat" or
                    workload=="bubble" and t["case"]=="bubble" or
                    workload=="multilingual" and t["group"]!="chat" and t["case"]!="bubble")]
                events=[e for t in cases for s in t["schedules"] if (s["width"],s["m"])==(width,batch)
                        for e in s["events"]]
                if not events:
                    continue
                starts=len(events); delivered=sum(e["prefix"] for e in events)
                assert delivered==sum(len(t["tokens"]) for t in cases)
                rejected=sum(e["m"]>e["prefix"] for e in events)
                checked=sum(e["checked_proposals"] for e in events)
                dropped=sum(e["shortlist_top1_misses"] for e in events)
                args=(events,model,pr["draft_ms_projection"],pr["kv_catchup_ms_projection"])
                values=estimate(*args,"mid")
                lower=estimate(*args,"low")
                upper=estimate(*args,"high")
                rows.append(dict(model=model,workload=workload,width=width,m=batch,rounds=starts,tokens=delivered,
                    tau=delivered/starts,replays=rejected,replay_rate=rejected/starts,
                    checked_draft_top1=checked,retained_draft_top1=checked-dropped,
                    m1_tps=1000/BASE[model][0],
                    p5_m1_replay_tps=delivered*1000/values[0],
                    p5_m1_replay_tps_min=delivered*1000/upper[0],p5_m1_replay_tps_max=delivered*1000/lower[0],
                    p5_m2_zero_replay_tps=delivered*1000/values[1],
                    p5_m2_zero_replay_tps_min=delivered*1000/upper[1],p5_m2_zero_replay_tps_max=delivered*1000/lower[1],
                    p5_m2_full_spill_overlap_tps=delivered*1000/values[2],
                    target_verify_ms=values[3],target_replay_ms=values[4],snapshot_extra_ms=values[5],
                    draft_invocations=values[6],canonical_kv_catchup_jobs=values[7]))
    return rows


def csv_out(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(root,out):
    profiles=[];results=[]
    for model in BASE:
        traces=json.loads((root/"results"/model/"traces.json").read_bytes())
        expanded=json.loads((root/"results"/f"{model}-bubble"/"traces.json").read_bytes())
        old=next(t for t in traces if t["case"]=="bubble")
        old["case"]="bubble-minimal"
        traces=traces+expanded
        prof=profile(root,model)
        profiles.extend(prof.values())
        results.extend(rows_for(model,prof,traces))
    csv_out(out/"draft-hardware.csv",profiles)
    csv_out(out/"decode-projections.csv",results)
    (out/"model-assumptions.json").write_text(json.dumps(dict(step21_ms_m1_m2_m4=BASE,
        tile_mhz=CLOCK,host_bridge_ms_per_call=HOST_PER_PASS,
        draft_kv_tail_ms=DERIVE_KV_TAIL,new_commit_mmio_ms=MVQ_CONTROL,
        additional_snapshot_hp3_gb_s=WR_BYTES_PER_MS/1000000,
        state_snapshot_bytes=STATE,known_output_boundary=True,
        m3_ms="midpoint of M2 and M4, min/max both included",
        zero_replay="all-prefix staged state; collect-only upper bound assumes fully overlapped extra writes",
        full_vocab="extrapolate measured 8K/32K head cycle slope, same body",
        timing_scope="warm decode projection; no actual C48A board test; prefill/draft KV warm excluded"),
        indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.root,a.out)
