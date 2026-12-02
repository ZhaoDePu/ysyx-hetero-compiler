#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
s=${C25B_SCRATCH:-/dev/shm/ysyx_c25b_pv}
root=/home/zdp/ysyx-migration/artifacts
old="$root/compiler-phase-c25-gen2-runtime-sdk-20261203-014943"
ref="$root/compiler-phase-c23-qwen15b-prep-20261201-165900/quality/1.5B-FP32"
bpe="$root/compiler-phase-c12-qwen25-smoothquant-20261127-130522/z15-qwen25-05b-c12-kit/tokenizer.bpe"
shape="$1"
shift
comparison=()
if [ "$shape" = 5 ]; then comparison=(--no-cross-model); fi
exec nice -n 15 ionice -c2 -n7 python3 -B -m tools.c25b.evaluate --prompts "$ref/prompts.json" \
  --reference "$ref" --library "$s/reference/q$shape.so" --tokenizer "$bpe" \
  --fib-check runtime/gpu/c22/check_fib.py "${comparison[@]}" "$@"
