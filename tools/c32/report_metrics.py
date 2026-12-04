
"""Merge observed raw s32 ranges and record measured partial Tile timing."""
import argparse
import csv
import json
from pathlib import Path


def read(p):
    return json.loads(p.read_bytes())


def produce(root):
    summaries={}
    all_rows=[]
    for model in ("0.8B","2B"):
        directory=root/"wave2"/model
        audits=[directory/"audit.json"]
        second=directory/"audit-fib-prefix.json"
        if second.exists():
            audits.append(second)
        mtp=root/"mtp"/model/"audit.json"
        if mtp.exists():
            audits.append(mtp)
        combined={}
        for f in audits:
            for k,v in read(f).items():
                if k not in combined:
                    combined[k]=v
                    continue
                c=combined[k]
                c["min"],c["max"]=min(c["min"],v["min"]),max(c["max"],v["max"])
                for field in ("invocations","fast","wide","outside_values"):
                    c[field]+=v[field]
        for name,v in sorted(combined.items()):
            all_rows.append(dict(model=model,tensor=name,observed_policy="wide" if v["wide"] else "fast",**v))
        summaries[model]=dict(projection_tensors=len(combined),
                              target_tensors=sum(not name.startswith("mtp.") for name in combined),
                              evaluated_trajectories=[str(x.relative_to(root)) for x in audits],
                              outside_tensors=[k for k,v in combined.items() if v["wide"]],
                              fast_invocations=sum(v["fast"] for v in combined.values()),
                              wide_invocations=sum(v["wide"] for v in combined.values()),
                              outside_values=sum(v["outside_values"] for v in combined.values()))
    (root/"cast-routing-observed.json").write_text(json.dumps(dict(
        default_for_proven_fast_range="40-byte fast entry",unknown_inputs="runtime vector guard",
        explicit_fallback="160-byte full-s32 entry",scope="no global bound inferred from finite traces",
        models=summaries),indent=2)+"\n")
    with (root/"s32-range-audit.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    names=("p2c-g64-tile","p2c-g64-optimized","p2c-g64-full-qkv","p2c-g64-full-qkv-opt","p2c-g64-swiglu")
    ledger=[]
    for name in names:
        m=read(root/"tile"/f"{name}.json")
        if m["status"]!="PASS" or m["ddr_diff_bytes"] or m["last_b_cycle"]>=m["cycles"]:
            raise ValueError("unverified RTL result")
        for clock in (150.0,166.665,200.0):
            ms=m["cycles"]/(clock*1000)
            ledger.append(dict(case=name,clock_MHz=clock,wall_ms=ms,**m,
                               sc_fraction=m["sc_cycles"]/m["cycles"],
                               payload_read_GB_s=m["ddr_read_bytes"]/(ms*1e6),
                               payload_write_GB_s=m["ddr_write_bytes"]/(ms*1e6)))
    with (root/"checkup-v2.2.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,list(ledger[0]))
        w.writeheader()
        w.writerows(ledger)
    (root/"checkup-v2.2.json").write_text(json.dumps(dict(
        scope="P2C-R2 frozen Tile Verilator with external AXI fixture",
        complete_layer0=None,complete_layer3=None,full_cps1_tok_per_s=None,runs=ledger),indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    produce(p.parse_args().archive)


if __name__=="__main__":
    main()
