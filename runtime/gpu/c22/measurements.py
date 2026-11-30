"""Combine standalone measurements and the frozen C21B projection ledger."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

parser = argparse.ArgumentParser()
parser.add_argument("log_dir", type=Path)
parser.add_argument("--baseline", type=Path, required=True)
args = parser.parse_args()

with (args.log_dir / "g12-kernels-bench.csv").open(newline="") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    rows = list(reader)
with (args.log_dir / "attention.csv").open(newline="") as f:
    rows += list(csv.DictReader(f, fieldnames=fieldnames))
if not rows or any(None in row.values() for row in rows):
    raise ValueError("incomplete measurement row")
invocations = {"rms": 49, "swi": 24, "attn": 24}
index = {(r["kernel"], int(r["layer"]), int(r["seq_len"])): int(r["cycles"]) for r in rows}
for row in rows:
    for mhz in (150, 200):
        row[f"decode_token_ms_at_{mhz}mhz"] = (
            f"{int(row['cycles']) * invocations[row['kernel']] / (1000 * mhz):.6f}"
        )
with (args.log_dir / "g12-kernels-combined.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=tuple(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

p = {}
with args.baseline.open(newline="") as f:
    points = {int(x["layer"]): x for x in csv.DictReader(f)
              if x["config"] == "C21B" and x["pos"] == "1"}
for k in ("wall", "tc", "vc", "dma", "overlap"):
    p[k] = sum(int(points[layer][k]) * n for layer, n in ((0, 1), (12, 22), (23, 1)))
wall_ms = p["wall"] / 200000
dual_ms = 131.48
hp3_ms = dual_ms - max(0, p["dma"] - p["overlap"]) / (3 * 200000)
top = {}
with (args.log_dir / "argmax.csv").open(newline="") as f:
    for _, kind, cycles, unmasked, score, masked, mask_score in csv.reader(f):
        top[kind] = {"cycles": int(cycles), "id_all": int(unmasked), "score_all": int(score),
                     "id_masked": int(masked), "score_masked": int(mask_score)}
head_words = 151936
model = {"c21b_wall_preferred_ms": dual_ms, "c21b_wall_from_pos1_sample_ms": wall_ms,
         "c21b_tc_vc_floor_ms": (p["tc"] + p["vc"]) / 200000,
         "hp3_scenario_projection_ms": hp3_ms, "assumed_cmdq_ms": 1.5,
         "top": top, "freq": {}}
for mhz in (150, 200):
    scale = 1000 * mhz
    rms = mean(index["rms", i, 32] for i in (0, 12, 23)) * 49 / scale
    swi = mean(index["swi", i, 32] for i in (0, 12, 23)) * 24 / scale
    core = top["real"]["cycles"] / scale
    top_cdc = head_words / scale
    attn = {seq: index["attn", 0, seq] * 24 / scale
            for seq in (32, 128, 256, 512) if ("attn", 0, seq) in index}
    model["freq"][mhz] = {"rms_ms": rms, "swiglu_ms": swi, "gqa_ms": attn,
                          "argmax_core_ms": core, "argmax_cdc_floor_ms": top_cdc,
                          "argmax_serial_ms": core + top_cdc,
                          "seq128_optimistic_dual_tok_s": 1000 / (dual_ms + rms + swi + attn[128] + 1.5),
                          "seq128_optimistic_hp3_tok_s": 1000 / (hp3_ms + rms + swi + attn[128] + 1.5)}
(args.log_dir / "throughput.json").write_text(json.dumps(model, indent=2) + "\n")
print(json.dumps(model, indent=2))
