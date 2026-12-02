#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
s=${C25B_SCRATCH:-/dev/shm/ysyx_c25b_pv}
d=$(cat "$s/archive")
root=/home/zdp/ysyx-migration
orig="$root/model-cache/qwen2.5-1.5b-instruct/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/model.safetensors"
cal="$root/artifacts/compiler-phase-c23-qwen15b-prep-20261201-165900/model-metadata/calibration.npz"
mkdir -p "$d/models"
for key in 1-50 2-50 1-75 2-75 1-85 2-85 1-60-sym; do
  fmt=${key%%-*}
  alpha=${key:2:2}
  args=()
  if [[ $key == *-sym ]]; then args=(--symmetric); fi
  nice -n 15 ionice -c2 -n7 python3 -B -m tools.c25.model_pack "$orig" "$cal" "$d/models/$key.vpack" \
     --shape 15 --fmt "$fmt" --alpha "0.$alpha" "${args[@]}"
  bash tools/c25b/run_quality.sh 15 --weights "$d/models/$key.vpack" --out "$d/cal-$key" --mode 3 --quick
done
