#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 2 ]]; then
  echo "usage: bash tools/c27/check_frozen.sh FROZEN_HANDOFF NEW_OUTPUT" >&2
  exit 2
fi
handoff=$(realpath "$1")
[[ ! -e "$2" ]] || { echo "Output must be a new directory" >&2; exit 2; }
mkdir -p "$2"
out=$(realpath "$2")
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
(cd "$handoff" && sha256sum -c SHA256SUMS.txt) >"$out/handoff-check.log"
python3 -B -m tools.c27.tile "$out/vectors" | tee "$out/fuzz.log"
iverilog -g2012 -s tb_tma_fuzz -o "$out/fuzz.vvp" tools/c27/tb_tma_fuzz.sv \
  "$handoff"/rtl/{a12_vq,a12_tma_engine,a12_tma,a12_tma_walk}.sv >"$out/build.log" 2>&1
for seed in {0..47}; do
  vvp "$out/fuzz.vvp" "+vectors=$out/vectors/rtl/$seed"
done >"$out/rtl.log"
vvp "$out/fuzz.vvp" +negative >"$out/negative.log"
vvp "$out/fuzz.vvp" +epoch >"$out/epoch.log"
for mode in {0..2}; do
  vvp "$out/fuzz.vvp" "+bench=$mode"
done >"$out/tma-measured.log"
test "$(grep -c '^C27_FROZEN_TILE_SUBSET_PASS' "$out/rtl.log")" -eq 48
grep -h '^C27_FROZEN_.*PASS' "$out"/{negative,epoch}.log
