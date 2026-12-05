"""Compile C41 health results from frozen-RTL evidence, without substituting estimates."""
import argparse
import csv
import json
from pathlib import Path


TERMINAL = {"commit","l0_probe","history_probe","head_probe"}


def read_result(path):
    if not path.is_file():
        return None
    rows=[json.loads(line) for line in path.read_text().splitlines()
          if line.startswith("{")]
    done=[row for row in rows if row.get("event") in TERMINAL]
    if not done:
        return None
    if len(done)!=1 or any(done[0][x]!=value for x,value in (
            ("starts",1),("sc_cycles",0),("ddr_diff_bytes",0))):
        raise ValueError(f"bad benchmark evidence {path}")
    return done[0]


def build(root, base):
    specs={
        "p3_first_08b": "p3-08b",
        "p3_first_2b": "p3-2b",
        "p3_pos1": "fast-p3-pos1",
        "p3_pos7": "p3-pos7",
        "p3_generic": "c41-generic",
        "p3_raw_ctx128": "fast-p3-l3",
        "p3_warm_ctx128": "fast-p3-l3-warm",
        "a15_l0": "a15-modern-l0",
        "a15_ctx128_warm": "a15-modern-l3-warm",
        "a15_ctx128_raw": "a15-modern-l3",
        "a15_vocab_head": "a15-modern-head",
    }
    rows={key:read_result(root/(stem+".jsonl")) for key,stem in specs.items()}
    # The hierarchical A15 TMA busy signal is not qualified with this
    # simulator. The externally counted AXI bytes and WALL remain valid.
    for key,row in rows.items():
        if row and key.startswith("a15"):
            for metric in ("tma_busy","all_engines_idle","compute_dma_overlap"):
                row.pop(metric,None)
    prev=read_result(base/"ctx128.jsonl")
    comparison={}
    if rows["p3_pos1"] is not None and rows["p3_pos7"] is not None:
        comparison["new_pl_slope_cycles_per_history_token"]=(rows["p3_pos7"]["cycles"]-rows["p3_pos1"]["cycles"])/6
    if prev:
        for scenario in ("p3_raw_ctx128","p3_warm_ctx128"):
            if rows[scenario]:
                comparison[scenario+"_cut_pct"]=100*(1-rows[scenario]["cycles"]/prev["cycles"])
    board={}
    with (root/"step18-p3-c40-ab-token-timing.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["run_steps"]=="8" and row["position"] in ("1","7") and row["variant"] in ("C39","C40"):
                board.setdefault(row["variant"],{})[row["position"]]=int(row["pl_cycles"])
    for tag,counts in board.items():
        if set(counts)=={"1","7"}:
            comparison[tag+"_board_slope_cycles_per_history_token"]=(counts["7"]-counts["1"])/6

    def entry(path):
        return json.loads(path.read_bytes()) if path.is_file() else None

    quality={}
    for trial in ("08b-8t","2b-8t","2b-fib"):
        evidence=entry(root/f"fast-strict-{trial}.json")
        if evidence is not None:
            quality[trial]={"steps":len(evidence["steps"]),
                            "output_tokens":[s["token"] for s in evidence["steps"]],
                            "fib_tests":evidence.get("fib_tests",[])}
    result={"scope":"frozen Tile replay with 80-cycle AXI RTT",
            "fpga_commit":"801601e0c73bb43a68e8fa36e8a6ccbc122824eb",
            "asic_commit":"aea2b6489a3d0d540a2257042ea985af7b7c5a41",
            "c40_l3":prev,"board_c39_c40":board,"comparison":comparison,
            "rtl":rows,"ordered_wave2_behavior":quality}
    (root/"checkup-v3.4.json").write_text(json.dumps(result,indent=2)+"\n")
    fields=("cycles","tc_busy","vc_busy","tma_busy","all_engines_idle",
            "compute_dma_overlap","vq_pushes","ddr_read_bytes","ddr_write_bytes",
            "position","history_valid","verified_bytes","ddr_diff_bytes","token")
    with (root/"c41-performance.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("evidence",*fields,"ms_150mhz","ms_501mhz","ms_705mhz"))
        for name,row in rows.items():
            if row:
                writer.writerow((name,*(row.get(key) for key in fields),
                                 row["cycles"]/150000,row["cycles"]/501000,row["cycles"]/705000))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("c40",type=Path)
    args=parser.parse_args()
    build(args.root,args.c40)
