"""Summarize replayed and planned C29 TC/SC evidence without conflating them."""
import argparse
import json
from pathlib import Path
import re


def measurement(path,marker):
    lines=[x for x in path.read_text().splitlines() if x.startswith(marker+" ")]
    if len(lines)!=1:
        raise ValueError(f"missing or duplicate {marker}: {path}")
    return {k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",lines[0])}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sc",type=Path)
    a=p.parse_args()
    d=a.sc
    projection=json.loads((d/"qkv-real.json").read_text())
    tc={}
    gpu={}
    schedule={}
    for stem in ("f1","f2","int8-g128"):
        t=measurement(d/f"tc-{stem}.log","C29_TC_PASS")
        smoke=re.findall(r"C28_ENGINE_JOB .* cycles=(\d+)",(d/f"tc-{stem}-iverilog.log").read_text())
        if len(smoke)!=1 or t["min_cycles"]!=t["max_cycles"] or int(smoke[0])!=t["min_cycles"]:
            raise ValueError("TC representative timing mismatch")
        tc[stem]=dict(t,iverilog_m1_cycles=int(smoke[0]))
        if stem=="int8-g128":
            continue
        s=measurement(d/f"full-{stem}.log","C29_SC_PASS")
        o=(d/f"qkv-{stem}-sc-rtl.fp32").read_bytes()
        if o!=(d/f"qkv-{stem}-golden.fp32").read_bytes() or s["bytes"]!=len(o):
            raise ValueError("complete SC output mismatch")
        gpu[stem]=s
        summary=json.loads((d/f"plan-{stem}.json").read_text())
        summary.pop("batches")
        schedule[stem]=summary
    ex=measurement(d/"sc-expand-rtl.log","C29_SC_EXPAND_PASS")
    ex.update(input_bytes=ex["bytes"]//2,clock_mhz_assumed=200,
              useful_mb_per_s=ex["bytes"]*100/ex["total_cycles"],
              logical_io_mb_per_s=ex["bytes"]*300/ex["total_cycles"])
    tile={}
    for mode in ("serial","parallel"):
        log=d/f"sc-tile-{mode}.log"
        if log.is_file() and log.read_text().find("C28_LADDER_PASS")!=-1:
            tile[mode]=measurement(log,"C28_LADDER_PASS")
    obj=dict(projection=projection,tc=tc,sc=gpu,sc_expand=ex,full_qkv_shared_tile=False,
             one_stripe_shared_tile=tile,schedules=schedule,
             tc_scope="Wave4 latest frozen outer adapter, one-cycle SRAM reply, full Verilator TC and representative four-state Icarus",
             sc_scope="G15D portable frozen adapter, one outstanding sideport request, external captured TC s48 array",
             interpretation="separate TC/SC traces, C99 differentiates terminal term-clipping flag from ordinary s48 accumulation clamping")
    (d/"sc-metrics.json").write_text(json.dumps(obj,indent=2)+"\n")
    print("C29_SC_LEDGER_PASS"); print(json.dumps(obj,indent=2))


if __name__=="__main__":
    main()
