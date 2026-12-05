"""Compact traffic accounting and Gen3 performance scenarios, not hardware runs."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from .wimage import HEAD


def traffic(manifest, context, m=1):
    target = dict(weight=0, metadata=0, pad=0)
    draft = dict(weight=0, metadata=0, pad=0)
    for name, z in manifest["matrices"].items():
        dst = draft if name.startswith("mtp.") else target
        dst["weight"] += z["payload_bytes"]
        dst["metadata"] += z["metadata_bytes"]
        dst["pad"] += z["zero_stripe_pad_bytes"]
    for name, z in manifest["aux"].items():
        dst = draft if name.startswith("mtp.") else target
        dst["aux"] = dst.get("aux", 0) + z["bytes"]
    k = manifest["matrices"][HEAD]["k"]
    target["embedding_read_row"] = m * (k//256*4096 + k//64*40)
    target["dn_read"] = target["dn_write"] = 18*16*128*128*4
    target["conv_read"] = target["conv_write"] = 18*6144*3*4
    target["kv_read"] = 6*1088*(context-1)
    target["kv_write"] = 6*1088*m
    target["top1"] = 4
    # Count traffic for the full exact shortlist verifier in the target.
    # The current draft benchmark sweeps the full tied vocabulary for each draft.
    tied = manifest["matrices"][HEAD]
    draft["tied_head_weight"] = tied["payload_bytes"]
    draft["tied_head_metadata"] = tied["metadata_bytes"]
    draft["embedding_read_row"] = k//256*4096 + k//64*40
    draft["kv_read_write"] = 1088*context
    draft["top1"] = 4
    return target,draft


def ledger(log):
    totals = Counter()
    for line in log.read_text().splitlines():
        event = json.loads(line)
        if event["event"] == "profile":
            for cmd, cycles, _count in event["vc"]:
                totals[cmd] += cycles
    if not totals:
        raise ValueError("missing C41 VC trace")
    return totals


def bounds(traffic_, payload_gb_s, tc_hz, lanes, m,
           vc_residue, context, legacy):
    pure_read = sum(traffic_[k] for k in ("weight","metadata","pad","aux","embedding_read_row"))
    mixed_read = sum(traffic_[k] for k in ("dn_read","conv_read","kv_read"))
    writes = sum(traffic_[k] for k in ("dn_write","conv_write","kv_write","top1"))
    eta = payload_gb_s/14.124
    # Three ports for pure weight reads. When writing, reserve HP3 for state.
    ddr = pure_read/(payload_gb_s*1e9) + max(mixed_read/(9.6e9*eta),writes/(4.8e9*eta))
    vc = vc_residue / tc_hz if legacy else (6 * 8 * 256 * 4 * context * m)/(16 * tc_hz)
    tc = (traffic_["weight"]*2)/(256*tc_hz)
    # Flex-TC consumes 256 W4 weights/cycle and broadcasts to M slots.
    # K=2 (M=3) activates three logical rows on a four-slot scenario.
    # One row element per active lane per cycle across each DNE phase.
    # Physical operation/retirement overlap is a scenario, not yet measured.
    dn = (18*16*128*128*m)/(lanes*tc_hz)
    control = .0005
    if legacy:
        fast = ddr+vc+control
        slow = fast+tc+dn
    else:
        fast = max(ddr,tc,dn,vc)+control+.004
        slow = max(ddr,tc,dn,vc)+control+.005+dn+vc
    return {"ddr_ms": ddr*1000, "tc_ideal_ms": tc*1000, "dne_ideal_ms": dn*1000,
            "vc_ms": vc*1000,"control_budget_ms": control*1000,
            "step_ms_min": fast*1000,"step_ms_max":slow*1000,
            "tps_min":1/slow,"tps_max":1/fast}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("c41",type=Path)
    args=p.parse_args()
    forecast=[]
    result={}
    for model, rtl in (("0.8B","p3-08b.jsonl"),("2B","p3-2b.jsonl")):
        opts={}
        result[model]=opts
        manifest=json.loads((args.archive/f"W-image-{model}/wimage.json").read_bytes())
        bench=json.loads((args.archive/f"bench-{model}.json").read_bytes())
        old_vc=ledger(args.c41/rtl)
        # 0x100 and 0x140 are the exact C41 cold and recurrent row-entry PCs.
        legacy = sum(n for op,n in old_vc.items() if op not in (0x100,0x140))
        opts["legacy_vc_cycles_sources"] = dict(rtl=rtl, residual_cycles=legacy, vc_by_pc=old_vc)
        mtp=[x for prompt in bench["prompts"].values() for x in prompt["mtp"]]
        tau={k:sum(x["total_tokens"] for x in mtp if x["k"]==k)/
               sum(x["rounds"] for x in mtp if x["k"]==k) for k in (1,2,3)}
        opts["mtp_tau"] = tau
        opts["traffic"]={}
        for ctx in (1,128,2048):
            target,draft=traffic(manifest,ctx)
            opts["traffic"][ctx]=dict(target=target,draft=draft,step_bytes=sum(target.values()),
                draft_step_bytes=sum(draft.values()),per_port_pure_weight_stripes=[
                    ((target["weight"]//4096+2-i)//3)*4096 for i in range(3)])
            for wave,lo,hi,mhz,lanes in (
                    (1,12.5,12.5,166.7,16),(2,12.7,13.5,166.7,16),
                    (3,12.7,13.5,200,32)):
                for k in ((0,1,2,3) if wave==3 else (0,)):
                    m=1+k
                    target,draft=traffic(manifest,ctx,m)
                    a=bounds(target,lo,mhz*1e6,lanes,m,legacy,ctx,wave==1)
                    b=bounds(target,hi,mhz*1e6,lanes,m,legacy,ctx,wave==1)
                    # Draft launches are autoregressive; debit every full tied-head reread.
                    # Optimistic full-bandwidth DMA-only bound for draft. The slow
                    # scenario adds the same serial tail budget per draft step.
                    draft_min=k*sum(draft.values())/(hi*1e6)
                    draft_max=k*(sum(draft.values())/(lo*1e6)+5)
                    committed=tau.get(k,1)
                    slow=a["step_ms_max"]+draft_max
                    fast=b["step_ms_min"]+draft_min
                    forecast.append(dict(model=model,context=ctx,wave=wave,tc_mhz=mhz,k=k,tau=committed,
                        ddr_ms_low=b["ddr_ms"],ddr_ms_high=a["ddr_ms"],tc_floor_ms=a["tc_ideal_ms"],
                        dne_floor_ms=a["dne_ideal_ms"],vc_scenario_ms=a["vc_ms"],
                        target_bytes=sum(target.values()),draft_bytes=k*sum(draft.values()),
                        ms_low=fast,ms_high=slow,tps_low=1000*committed/slow,
                        tps_high=1000*committed/fast))
    out=args.archive
    (out/"performance.json").write_text(json.dumps(dict(accounting=result,forecast=forecast),indent=2)+"\n")
    with (out/"performance.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(forecast[0]))
        writer.writeheader()
        writer.writerows(forecast)


if __name__=="__main__":
    main()
