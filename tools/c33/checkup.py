"""Build a measured scope ledger without extrapolating unexecuted layers."""
import argparse
import json
from pathlib import Path

CASES = ("qkv", "down-first", "down-full", "ffn-l0", "ffn-l3", "l3-front", "head-slices")
FREQUENCIES = (150, 166.665, 200)


def make(root, baseline):
    scopes = {}
    for name in CASES:
        case = root / "final" / name
        measured = json.loads((case/"p2c.json").read_bytes())
        binding = json.loads((case/"case.json").read_bytes())
        if (measured["status"], measured["ddr_diff_bytes"], measured["sc_cycles"], measured["starts"]) != (
            "PASS", 0, 0, 1
        ):
            raise ValueError(f"{name} is not an accepted P2C scope")
        measured["binding"] = binding
        measured["frequency_ms"] = {str(f): measured["cycles"]/(1000*f) for f in FREQUENCIES}
        scopes[name] = measured
    for name, prior in (("qkv", "p2c-g64-full-qkv-opt"), ("down-first", "p2c-g64-swiglu")):
        old = json.loads((baseline/"tile"/f"{prior}.json").read_bytes())
        s = scopes[name]
        s["c32_cycles"] = old["cycles"]
        s["c32_sc_cycles"] = old["sc_cycles"]
        s["wall_cycle_reduction_pct"] = 100*(old["cycles"]-s["cycles"])/old["cycles"]
    unmet = dict(layer0="UNVERIFIED_FULL_LAYER_DN_CONV_STATE_AND_O_BRIDGE",
                 layer3="UNVERIFIED_FULL_LAYER_ROPE_GQA_KV_AND_O_BRIDGE",
                 cps1="NO_EXECUTABLE_24_LAYER_CONSUMER",
                 end_to_end_model_tok_s="UNAVAILABLE_WITHOUT_INTEGRATED_LAYERS")
    body = dict(schema="checkup-v2.2", rtl_revision="388faab17b6ff02cc79acf944fd26d6e666dedc8",
                evidence="frozen P2C-R2 Verilator standalone Tile", complete_full_model=False,
                measured=scopes, acceptance=unmet,
                model_rates={model:{str(ctx): {str(f): unmet["end_to_end_model_tok_s"]
                                               for f in FREQUENCIES} for ctx in (128, 2048)}
                             for model in ("0.8B", "2B")},
                p3=dict(status="architecture estimate only", quantitative_scope="per G64 group",
                        quantpack_target_cycles_per_group=[32, 64], measured_p2c_vc_cycles_96_groups=894318))
    (root/"checkup-v2.2.json").write_text(json.dumps(body, indent=2)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("c32", type=Path)
    a = p.parse_args()
    make(a.archive, a.c32)


if __name__ == "__main__":
    main()
