# Valence C24 Gen2 offline qualification

The C23 production and golden sources are read-only inputs. Run from the repository root. The examples take assets from the local archival cache.

- Set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`, then run `python3 -B -m tools.c24.build_references /private/dir/bin`. Give each evaluation its own output directory.
- Run `python3 -B -m tools.c24.attention --help` for the short and full 8,192-token paired passes. The C23 W4 image embeds only 2,048 RoPE rows. The private long driver regenerates the Q16 table with the same official theta and extends KV8 allocation to 8,192. Short unrounded outputs are required to equal the archived C23 first-step logits. The full-context path writes the four-byte logits across the vocabulary for each boundary.
- `python3 -B -m tools.c24.check /private/dir/bin/q15.so /private/dir/pv-unit.csv` checks PV tiles from an independent NumPy reference. The P=FP path uses the original Q24 exp LUT weights, without rounding the folded probability to INT8.
- `python3 -B -m tools.c24.speculate --help` uses local Qwen 0.5B S3-H2 against 1.5B W4-Full. M counts target rows including one correction or bonus. It measures end-to-end token acceptance in software. The output timings reflect serial CPU references.
- `gcc -std=c99 -O3 -mavx2 -ffp-contract=off -Wall -Wextra -Werror tools/c24/delta.c -o /private/dir/delta` and `/private/dir/delta /private/dir/delta.csv` run the FP32/BF16 experiment. The frozen architecture has no SFU ROM coefficients or FP32 reduction lane map. This reference proposes a fixed numerical order and deterministic SFU implementation. Cross-check numerical vectors again after Wave 2 fixes the final ROM and tree.
- `python3 -B -m tools.c24.cycles /private/dir/cycles` emits the model summaries and per-Tile/per-layer event trace. The trace uses explicit bandwidth, layer weights, per-port service and overlap assumptions. Its values are not measured RTL or silicon cycles.
