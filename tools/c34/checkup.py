"""Build the C34 performance ledger from the emitted fixtures and RTL results."""
import argparse
import csv
import json
from pathlib import Path

FREQUENCIES = (145, 150, 166.665, 200)
CONTEXTS = (128, 2048)


def load_case(archive, name):
    path = archive / name
    case = json.loads((path / "case.json").read_bytes())
    replay = json.loads((path / "p2c.json").read_bytes())
    if (replay["status"] != "PASS" or replay["ddr_diff_bytes"] or replay["starts"] != 1
            or replay["sc_cycles"] or not 0 < replay["last_b_cycle"] < replay["cycles"]
            or case["outputs"] != replay["golden_bytes"]):
        raise ValueError(f"{name}: missing successful single-START zero-SC replay")
    return {"case": case, "rtl": replay,
            "ms_at_mhz": {str(mhz): replay["cycles"] / (mhz * 1000) for mhz in FREQUENCIES}}


def report(archive):
    measurements = {name: load_case(archive, name) for name in (
        "layer0", "layer3-compact", "top1-0.8B", "top1-2B", "top1-ties")}
    dn, fa = (measurements[name]["rtl"] for name in ("layer0", "layer3-compact"))
    layer_cycles = 18 * dn["cycles"] + 6 * fa["cycles"]
    vc_cycles = 18 * dn["vc_busy_cycles"] + 6 * fa["vc_busy_cycles"]
    half_vc_cycles = layer_cycles - vc_cycles / 2
    layer_repeat = []
    for mhz in FREQUENCIES:
        clocks = mhz * 1000000
        layer_repeat.append({
            "clock_mhz": mhz, "p2c_layers_only_ms": 1000 * layer_cycles / clocks,
            "p2c_layers_only_repeats_per_s": clocks / layer_cycles,
            "hypothetical_half_vc_layers_only_ms": 1000 * half_vc_cycles / clocks,
            "hypothetical_half_vc_layers_only_repeats_per_s": clocks / half_vc_cycles,
        })
    deployment = []
    for model in ("0.8B", "2B"):
        for ctx in CONTEXTS:
            reason = f"缺少 ctx={ctx} 打包历史 KV8 连续实测及 LM Head 投影与 CPS1 闭环"
            if model == "2B":
                reason = "缺少 2B 真整层校准与 24 层 CPS1 闭环；" + reason
            for mhz in FREQUENCIES:
                deployment.append({"model": model, "ctx_tokens": ctx, "clock_mhz": mhz,
                                   "p2c_e2e_tok_s": "UNMEASURED",
                                   "p3_e2e_tok_s": "UNMEASURED", "reason": reason})
    return {"schema": "checkup-v2.2", "status": "candidate",
            "rtl_commit": "388faab17b6ff02cc79acf944fd26d6e666dedc8",
            "rtl_measurements": measurements,
            "representative_0.8B_layer_repeat": {
                "scope": "Sensitivity only: 18 measured L0 and 6 measured L3 at ctx=2, excluding LM projection/Top-1/host/state relay. Does not represent full-model tok/s.",
                "reference_cycles": layer_cycles, "reference_vc_cycles": vc_cycles,
                "half_vc_assumption": "Half of measured VC cycles vanish; all other cycles remain unchanged. Not a P3 measurement or full I2F/QuantPack model.",
                "frequency_sensitivity": layer_repeat},
            "deployment": deployment}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    ledger = report(args.archive)
    (args.archive / "checkup-v2.2.json").write_text(
        json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (args.archive / "checkup-v2.2.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ("case", "cycles", "tc_busy_cycles", "vc_busy_cycles", "tma_busy_cycles",
                  "sc_cycles", "npc_live_cycles", "vc_tma_overlap_cycles",
                  "tc_tma_overlap_cycles", "vc_tc_overlap_cycles", "golden_bytes",
                  "ddr_diff_bytes", "starts", "pushes", "last_b_cycle", "ddr_read_bytes",
                  "ddr_write_bytes")
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for name, data in ledger["rtl_measurements"].items():
            writer.writerow({"case": name, **data["rtl"]})


if __name__ == "__main__":
    main()
