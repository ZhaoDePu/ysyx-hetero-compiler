
"""Produce C31's measured partial-layer ledger, with full-layer gates explicit."""
import argparse
import csv
import json
import re
from pathlib import Path


def load(path):
    return json.loads(path.read_bytes())


def ledgers(directory):
    stages=[]
    for p in sorted((directory/"layer-stage-logs").glob("*.json")):
        case=load(p)
        mode=p.name.split("-",1)[0]
        for measure in case["measurements"]:
            stages.append(dict(implementation=mode,case=case["case"],**measure))
    scope={
        "dn-batch":"0.8B L0 DN 32 actual state rows, pre-DN inputs prepared from C26",
        "qwen35-08b-l0-cast":"0.8B L0 QKV + unrestricted Q16 conversion",
        "qwen35-2b-l0-cast":"2B L0 QKV + unrestricted Q16 conversion",
    }
    tiles=[]
    for case,detail in scope.items():
        for mode in ("a13","p2c"):
            p=directory/"tile-state"/f"{mode}-{case}.json"
            simulator="Verilator"
            if case=="dn-batch" and mode=="a13":
                simulator="Icarus four-state single-AR"
                log=(directory/"a13-dn-four-state"/"run.log").read_text()
                hit=re.search(r"^C31_DN_TILE_PASS (.*)$",log,re.M)
                if not hit:
                    raise ValueError("A13 four-state DN gate did not pass")
                d=dict((k,int(v)) for k,v in (x.split("=") for x in hit[1].split()))
                o=dict(status="PASS",cycles=d["cycles"],tc_busy_cycles=0,tc_issue_cycles=0,
                       vc_busy_cycles=d["vc_busy"],tma_busy_cycles=d["tma_busy"],
                       vc_tma_overlap_cycles=d["vc_tma_overlap"],tc_tma_overlap_cycles=0,
                       tc_jobs=0,mailbox_acks=0,ar_bursts=d["ar"],aw_bursts=d["aw"],b_responses=d["b"],
                       ddr_read_bytes=114688,ddr_write_bytes=d["checked"],last_b_cycle=d["last_b"],
                       golden_bytes=d["checked"],ddr_diff_bytes=0,starts=1,pushes=36,
                       serialized=True,read_rtt_cycles=80,tc_busy_fraction=0,tc_issue_fraction=0)
            else:
                o=load(p)
            if o["status"]!="PASS" or o["ddr_diff_bytes"] or o["last_b_cycle"]>=o["cycles"]:
                raise ValueError(f"unsafe or mismatched Tile result: {p}")
            for clock in (150,166.665,200):
                cycles=o["cycles"]
                ms=cycles/(clock*1000)
                tiles.append(dict(implementation=mode,simulator=simulator,case=case,scope=detail,mhz=clock,
                                  wall_ms=ms,**o,vc_occupancy=o["vc_busy_cycles"]/cycles,
                                  tma_occupancy=o["tma_busy_cycles"]/cycles,
                                  tc_tma_overlap_rate=o["tc_tma_overlap_cycles"]/cycles,
                                  vc_tma_overlap_rate=o["vc_tma_overlap_cycles"]/cycles,
                                  ddr_read_GB_s=o["ddr_read_bytes"]/(ms*1e6),
                                  ddr_write_GB_s=o["ddr_write_bytes"]/(ms*1e6)))
    return {"schema":"C31Checkup/2.1","timing_measurement":"frozen RTL with AXI burst fixture",
            "representative_complete_layer_wall":{"layer0":None,"layer3":None},
            "full_model_tps":None,"tile_runs":tiles,"prelayer_boundaries":stages}


def output(archive):
    info=ledgers(archive)
    for key,name in (("tile_runs","checkup-v2.1.csv"),("prelayer_boundaries","numerics.csv")):
        rows=info[key]
        with (archive/name).open("w",newline="") as f:
            w=csv.DictWriter(f,list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (archive/"checkup-v2.1.json").write_text(json.dumps(info,indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    a=p.parse_args()
    output(a.archive)


if __name__=="__main__":
    main()
