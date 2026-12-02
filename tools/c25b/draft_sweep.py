"""Measure real draft predictions once on the native target path, then sweep K exactly."""
import argparse
import json
from pathlib import Path
import time

from sim.gen2_cycle_sim import full_model
from tools.c24.attention import table
from tools.c24.speculate import pick
from tools.c25b.evaluate import Reference
from tools.c23_qwen15b_eval import V


def acceptance(native, draft, k, rounds):
    if not 1 <= k <= 4:
        raise ValueError("K must be in [1,4]")
    cursor = 0
    counts = []
    for _ in range(rounds):
        row = 0
        if cursor+k >= len(native) or cursor+k > len(draft):
            raise ValueError("insufficient frozen target tokens")
        while row < k and draft[cursor+row] == native[cursor+row]:
            row += 1
        counts.append(row)
        cursor += row+1
    return counts


def predict(args, prompts, native_ids, depth):
    model = Reference(args.draft_lib,args.draft,0,depth)
    predictions, elapsed = {}, {}
    try:
        for name, prefix in prompts.items():
            model.lib.q15_reset(model.state)
            for tok in prefix[:-1]:
                model.step(tok,False)
            ids = native_ids[name]
            start = time.perf_counter()
            out = []
            for tok in prefix[-1:] + ids[:-1]:
                model.step(tok,True)
                out.append(pick(model.score,V))
            predictions[name] = out
            elapsed[name] = time.perf_counter()-start
    finally:
        model.lib.q15_close(model.state)
    return predictions, elapsed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("draft-lib","draft","prompts","gold1","gold2","target1","target2","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--rounds",type=int,default=12)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    all_prompts={r["name"]:r["ids"] for r in json.loads(a.prompts.read_text())}
    prompts={k:all_prompts[k] for k in ("p1","p2","fib")}
    parent=json.loads(a.draft.with_suffix(".json").read_text())
    depth_weights={24:parent["bytes"]}
    extent=parent["matrices"]["embedding/lm_head"]
    hbytes=extent["end"]-extent["packed"]
    for depth in (8,12):
        # File offsets include actual alignment, gamma, and bias through the
        # first projection region of the unused layer. The RoPE/exp trailer
        # remains resident unchanged. Shared tied head is mandatory at all depths.
        layers=parent["matrices"]
        unused=min(m["packed"] for k,m in layers.items() if k.startswith(f"{depth}."))
        model_end=max(m["end"] for m in layers.values())
        depth_weights[depth]=unused+parent["bytes"]-model_end
    raw, totals = [], []
    for fmt,gold,target in ((1,a.gold1,a.target1),(2,a.gold2,a.target2)):
        weights=target.stat().st_size
        wanted=a.rounds*5
        native={k:list(map(int,(gold/f"{k}.ids").read_text().split()))[:wanted] for k in prompts}
        if min(map(len,native.values()))<wanted:
            raise ValueError("frozen greedy trace too short")
        for depth,wbytes in depth_weights.items():
            pred,elapsed=predict(a,prompts,native,depth)
            for k in range(1,5):
                subsets=[]
                for prompt in prompts:
                    counts=acceptance(native[prompt],pred[prompt],k,a.rounds)
                    delivered=a.rounds+sum(counts)
                    steps=a.rounds*k+counts.count(k)
                    dbytes=steps*wbytes
                    row=dict(target_fmt=fmt,depth=depth,k=k,m=k+1,prompt=prompt,rounds=a.rounds,
                             accepted=sum(counts),delivered=delivered,tau=delivered/a.rounds,
                             draft_steps=steps,draft_weight_bytes=dbytes,
                             match=delivered,draft_proxy_seconds=elapsed[prompt],
                             prefixes=" ".join(map(str,counts)))
                    raw.append(row)
                    subsets.append(row)
                rounds=3*a.rounds
                tau=sum(r["delivered"] for r in subsets)/rounds
                steps=sum(r["draft_steps"] for r in subsets)/rounds
                b=steps*wbytes
                for bw in (10e9,12e9):
                    ids=75 if bw==12e9 else 63
                    t,_,_=full_model("q15",weights,1,200,bw,k+1,fmt,128,ids)
                    d,_,_=full_model("q05",wbytes,1,200,bw,1,1,128,ids,
                                     layers_override=depth,head_fraction=hbytes/wbytes)
                    totals.append(dict(target_fmt=fmt,depth=depth,k=k,m=k+1,rounds=rounds,tau=tau,
                                       accepted=sum(r["accepted"] for r in subsets),
                                       matched=sum(r["match"] for r in subsets),
                                       draft_steps_per_round=steps,draft_pack_bytes=wbytes,
                                       draft_share_pct=100*b/(b+weights),bw_GB_s=bw/1e9,
                                       target_ms=t/200e3,draft_transport_ms=1000*b/bw,
                                       draft_schedule_ms=steps*d/200e3,
                                       ideal_tok_s=tau/(t/200e6+b/bw),
                                       serial_tok_s=tau/((t+steps*d)/200e6)))
                print(fmt,depth,k,round(tau,3),flush=True)
        table(a.out/"draft-prompts.csv",raw)
        table(a.out/"draft-summary.csv",totals)


if __name__=="__main__":
    main()
