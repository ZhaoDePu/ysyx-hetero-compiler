"""Validate C36 results and write a reproducible first-token performance ledger."""
import argparse
import csv
import json
from pathlib import Path
import struct


CLOCKS=(149_975_887,200_000_000)
METRICS=("cycles","tc_busy_cycles","tc_issue_cycles","vc_busy_cycles","tma_busy_cycles",
         "sc_cycles","npc_live_cycles","vc_tma_overlap_cycles","tc_tma_overlap_cycles",
         "vc_tc_overlap_cycles","ddr_read_bytes","ddr_write_bytes","golden_bytes",
         "ddr_diff_bytes","tc_jobs","pushes","starts")


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def totals(rows):
    return {key:sum(r[key] for r in rows) for key in METRICS}


def require(valid, label):
    if not valid:
        raise ValueError(f"C36 acceptance requires {label}")


def exact(row):
    return (row["status"]=="PASS" and row["ddr_diff_bytes"]==0 and row["sc_cycles"]==0
            and row["starts"]==1 and row["last_b_cycle"]<row["cycles"]
            and row["aw_bursts"]==row["b_responses"] and row["golden_bytes"]==row["ddr_write_bytes"])


def evaluation(root):
    independently_verified = {}
    for model in ("08b","2b"):
        trace=json.loads((root/f"reference-{model}.json").read_bytes())
        mtp=json.loads((root/f"mtp-{model}.json").read_bytes())
        require(len(trace)==8 and len(mtp)>1 and (root/f"reference-mtp-{model}.json").read_bytes()
                ==(root/f"reference-{model}.json").read_bytes(),f"{model} C99 reference and MTP reference")
        independently_verified[model]={
            "tokens":[r["token"] for r in trace],
            "mtp_accepted":sum(r["accepted"] for r in mtp),
            "mtp_rejected":sum(not r["accepted"] and not r["forced_reject"] for r in mtp),
            "mtp_forced_rejected":sum(r["forced_reject"] for r in mtp),
        }
    fib=json.loads((root/"fib-tests.json").read_bytes())
    require(len(fib)==6 and all(r["actual"]==r["expected"] for r in fib),"Fibonacci 6/6")
    return independently_verified


def collect(root):
    candidates=records(root/"rtl.jsonl")
    require(len(candidates)>=26, "25 RTL stages followed by a commit")
    rows,commit=candidates[:25],candidates[25]
    require([r["stage"] for r in rows]==list(range(25)) and all(exact(r) for r in rows),
            "ordered exact RTL stages with no SC and final B preceding IRQ")
    require([r["epoch"] for r in rows]==list(range(rows[0]["epoch"],rows[0]["epoch"]+25)),
            "successive epochs from one frozen Tile instance")
    summary=totals(rows)
    require(commit.get("event")=="commit" and commit["position"]==0
            and commit["cycles"]==summary["cycles"],"matching complete token cycle total")

    long=records(root/"rtl-ctx128.jsonl")
    require(len(long)==11 and all(exact(r) and r["stage"]==3 for r in long[:-1])
            and long[-1].get("event")=="history_probe" and long[-1]["context"]==128
            and long[-1]["chunks"]==9 and long[-1]["cycles"]==sum(r["cycles"] for r in long[:-1])
            and (root/"rtl-ctx128.pass").is_file(),"native 128-token KV8 and final cache comparison")
    fault=records(root/"rtl-fault.jsonl")
    require(len(fault)==3 and fault[1]["event"]=="fault" and fault[2]["event"]=="fault_rejected"
            and fault[1]["last_b"]<fault[1]["cycles"] and fault[2]["committed_unchanged_bytes"]==20201472,
            "last-B SLVERR leaves the committed state bank unchanged")
    cpu=evaluation(root)
    require(commit["token"]==cpu["08b"]["tokens"][0],"matching full-vocabulary greedy token")
    plan=json.loads((root/"stages8"/"plan.json").read_bytes())
    layout=struct.unpack("<10I",(root/"stages8"/"plan.bin").read_bytes())
    require(plan["pool_bytes"]==layout[2]<=496*2**20 and layout[1]==436871168,"0.8B low pool")
    shapes=[s for t in plan["tokens"] for s in t["stages"]]
    wide=[s for s in shapes[:25][4]["oracle_projections"] if s["wide"]]
    require(any(r["name"]=="linear_attn.in_proj_qkv" and r["s32_max"]>=2**22 for r in wide),"L4 wide cast")
    rates=[]
    for hz in CLOCKS:
        ms=summary["cycles"]/hz*1000
        rates.append(dict(clock_hz=hz, rtl_pl_ms=ms, rtl_pl_tokens_per_s=1000/ms))
    ms=rates[0]["rtl_pl_ms"]
    return dict(schema="C36 checkup-v2.4",model="Qwen3.5-0.8B W4+zp",physical_board_c36_tested=False,
                rtl_source="P2C-R2 388faab17b6ff02cc79acf944fd26d6e666dedc8",context=1,
                mechanism="24 per-layer STARTs plus a final RMSNorm/whole LM Head START with one shared DDR pool",
                complete_rtl_tokens=1,first_prompt_id=commit["input"],first_generated_id=commit["token"],
                vocab_size=248320,first_token=summary,stages=rows,
                pool=dict(physical_base=0x40000000,aperture_bytes=512*2**20,limit_bytes=496*2**20,
                          native_weights=layout[1],high_water=layout[2],hidden_offset=layout[3],
                          constants_offset=layout[8],scratch_offset=layout[9],
                          max_tcm_image=max(s["npc_bytes"] for s in shapes),
                          max_vc_image=max(s["vc_bytes"] for s in shapes)),
                l4_wide_cast=wide,long_context_l3=dict(**long[-1],tested_bytes=sum(r["golden_bytes"] for r in long[:-1])),
                failed_b=fault[2],reference=cpu,fib_tests=6,
                frequencies=rates,step18_board_projection=dict(
                    clock_hz=CLOCKS[0],calibration_pct=[2.2,3.0],pl_ms=[ms*1.022,ms*1.03],
                    pl_tokens_per_s=[1000/(ms*1.03),1000/(ms*1.022)],
                    excludes="PS DDR staging, TCM/VC upload, mmap, and IRQ scheduling",
                    baseline_board_step18_cycles=dict(l0=8393933,l3=3190102,top1_without_projection=5761629),
                    baseline_c34_rtl_cycles=dict(l0=8209735,l3=3098519,top1_without_projection=5734470)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    args=parser.parse_args()
    dest=args.archive
    report=collect(dest)
    (dest/"checkup-v2.4.json").write_text(json.dumps(report,indent=2)+"\n")
    with (dest/"rtl-token0-cycles.csv").open("w",newline="") as f:
        output=csv.writer(f)
        output.writerow(("stage","epoch",*METRICS))
        output.writerows((r["stage"],r["epoch"],*(r[key] for key in METRICS)) for r in report["stages"])


if __name__=="__main__":
    main()
