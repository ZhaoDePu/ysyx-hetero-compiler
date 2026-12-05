"""Run an FPGA-supplied autonomous tile harness and check C44 dumps."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

READ_KEYS=("ar_wait_cyc","r_valid_cyc","r_backpressure_cyc","max_inflight")
COUNTERS={
    "HP0":READ_KEYS,"HP1":READ_KEYS,"HP3":READ_KEYS,
    "HP3_WR":("aw_cyc","w_valid_cyc","b_count","final_b_drain_cyc"),
    "WSE_FIFO":("reorder_hol_cyc","wgt_fifo_empty_cyc","wgt_fifo_full_cyc","hp3_dyn_rd_ar_count"),
    "ENGINE_BUSY":("tc_busy_cyc","dne_busy_cyc","vpu_gqa_busy_cyc","disp_stall_cyc"),
}
CHECKS={
    0:("bond-output.f32","state-shadow.dn","state-shadow.conv"),
    3:("bond-output.f32","kv-shadow.record"),
    255:("bond-normalized.f32","logits.s32","slot0.gold"),
}


def checked_case(fixture, output):
    spec=json.loads((fixture/"scenario.json").read_bytes())
    for name in CHECKS[spec["layer"]]:
        want=(fixture/name).read_bytes()
        got=(output/name).read_bytes()
        if name=="slot0.gold":
            want,got=want[:8],got[:8]
        if got!=want:
            raise ValueError(f"{fixture}: {name} differs")
    tx=json.loads((output/"result.json").read_bytes())
    fields=("wall_cycles","last_b_cycle","barrier_cycle")
    if not all(type(tx[k]) is int and tx[k]>0 for k in fields):
        raise ValueError("missing real cycle evidence")
    if tx["error"] or tx["starts"]!=1 or not tx["last_b_cycle"]<=tx["barrier_cycle"]<=tx["wall_cycles"]:
        raise ValueError("error, duplicate START or premature barrier")
    counters=tx["counters"]
    values={}
    for port,keys in COUNTERS.items():
        if any(type(counters[port][key]) is not int or counters[port][key]<0 for key in keys):
            raise ValueError("invalid hardware counters")
        values.update({f"{port}.{key}":counters[port][key] for key in keys})
    return {k:tx[k] for k in fields}|values


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("rtl","runner","fixtures","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    rtl,runner,fixtures,output=(x.resolve() for x in (a.rtl,a.runner,a.fixtures,a.output))
    if not rtl.is_dir() or not runner.is_file() or not fixtures.is_dir():
        p.error("provide a P4-M3 RTL snapshot and its autonomous layer adapter")
    output.mkdir()
    results=[]
    for sim in ("iverilog","verilator"):
        for model in ("0.8B","2B"):
            folder=fixtures/model
            for case in sorted(folder.glob("*-pos*")):
                out=output/sim/model/case.name
                out.mkdir(parents=True)
                with (out/"run.log").open("w") as log:
                    subprocess.run(["nice","-n","15","ionice","-c","3",str(runner),
                                    "--rtl",str(rtl),"--sim",sim,"--fixture",str(case),
                                    "--aux",str(folder/f"aux-{model}.bin"),"--output",str(out)],
                                    cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True)
                results.append({"sim":sim,"model":model,"case":case.name,**checked_case(case,out)})
    if len(results)!=24:
        raise ValueError("full P4-M3 candidate suite must contain 24 simulator/model/case pairs")
    with (output/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)


if __name__=="__main__":
    main()
