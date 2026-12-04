"""C35 clock conversion and resource ledger with explicit validation scope."""
import argparse
import csv
import json
from pathlib import Path

CLOCKS = (149.976, 200.0)
CASES = ("native-kv-ctx2", "native-kv-ctx8", "l3-packed-ctx2", "l3-packed-ctx8",
         "delta-pair", "head-full", "linked-ctx2", "head-2B-window",
         "l3-final-ctx2", "l3-final-ctx8")


def ledger(archive):
    rows, pending = {}, {}
    for name in CASES:
        case = archive/name
        result = case/"p2c.json"
        if not result.exists() or not result.stat().st_size:
            pending[name] = "verification did not produce a PASS result"
            continue
        r = json.loads(result.read_bytes())
        m = json.loads((case/"case.json").read_bytes())
        if (r.get("status") != "PASS" or r["ddr_diff_bytes"] or r["sc_cycles"]
                or r["starts"] != 1 or r["last_b_cycle"] >= r["cycles"] or r["golden_bytes"] != m["outputs"]):
            raise ValueError(f"invalid frozen-RTL result in {name}")
        if (case/"observed.bin").read_bytes() != (case/"ddr_expected.bin").read_bytes():
            raise ValueError(f"RTL data differ in {name}")
        rows[name] = {"case": m, "rtl": r,
                      "ms_at_mhz": {str(f): r["cycles"]/(f*1000) for f in CLOCKS}}
    prefix = "l3-final" if all(f"l3-final-ctx{x}" in rows for x in (2,8)) else "l3-packed"
    short, longer = (rows[f"{prefix}-ctx{x}"]["rtl"] for x in (2,8))
    slope = (longer["cycles"]-short["cycles"])/6
    byte_slope = (longer["ddr_read_bytes"]-short["ddr_read_bytes"])/6
    fault = archive/"l3-packed-ctx2"/"slverr.json"
    fault_result = json.loads(fault.read_bytes()) if fault.exists() and fault.stat().st_size else "UNVERIFIED"
    if isinstance(fault_result,dict) and fault_result["status"] != "PASS_FAIL_B_REJECTED":
        raise ValueError("unexpected AXI fault result")
    signals = []
    if "delta-pair" in rows and "head-full" in rows:
        fixed = 9 * rows["delta-pair"]["rtl"]["cycles"] + rows["head-full"]["rtl"]["cycles"]
        for f in CLOCKS:
            for n in (2,8):
                wall = fixed + 6 * rows[f"{prefix}-ctx{n}"]["rtl"]["cycles"]
                signals.append(dict(frequency_mhz=f, context=n, cycles=wall,
                                    representative_ms=wall/(f*1000), repeats_per_s=f*1e6/wall))
    return {"schema":"checkup-v2.3", "status":"candidate",
            "rtl_commit":"388faab17b6ff02cc79acf944fd26d6e666dedc8",
            "measurements":rows, "missing_measurements":pending, "last_b_fault":fault_result,
            "l3_native_cache_observed_slope":{
                "context_samples":[2,8], "replay_prefix":prefix, "cycles_per_added_token":slope,
                "read_bytes_per_added_token":byte_slope,
                "scope":"finite difference only; current transpose and tile schedule has no long-context measurement"},
            "0.8B_measured_replay_sum":{
                "scope":"9 adjacent DeltaNet pairs + 6 representative L3 invocations + a complete tied head. Excludes embedding/host and emulates no inter-layer dependencies across separate measurements.",
                "frequency_sensitivity":signals},
            "deployment":[{"model":model,"context":ctx,"frequency_mhz":f,"e2e_tok_s":"UNMEASURED",
                           "reason":"full 24-layer runtime CPS1, native long-context cache, and continuous closed-loop token verification remain unqualified"}
                          for model in ("0.8B","2B") for ctx in (128,2048) for f in CLOCKS]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    a=p.parse_args()
    history = ledger(a.archive)
    (a.archive/"checkup-v2.3.json").write_text(
        json.dumps(history,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    with (a.archive/"checkup-v2.3.csv").open("w",encoding="utf-8",newline="") as stream:
        columns = ("case","cycles","tc_busy_cycles","vc_busy_cycles","tma_busy_cycles","sc_cycles",
                   "starts","ddr_diff_bytes","golden_bytes","ddr_read_bytes","ddr_write_bytes")
        writer=csv.DictWriter(stream,fieldnames=columns,extrasaction="ignore")
        writer.writeheader()
        for name,item in history["measurements"].items():
            writer.writerow({"case":name,**item["rtl"]})


if __name__=="__main__":
    main()
