#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
model=${MODEL:-0.8B}
ctx=${CTX:-128}
mode=${PLAN_MODE:-single}
case "$model" in
    0.8B) dev=/dev/valence_cbuf;;
    2B) dev=/dev/valence_cbuf_high;;
    *) echo "MODEL must be 0.8B or 2B" >&2; exit 2;;
esac
case "$ctx" in 128|512|1024|2048) ;; *) echo "Unsupported CTX" >&2; exit 2;; esac
case "$mode" in single|dual) ;; *) echo "Unsupported PLAN_MODE" >&2; exit 2;; esac
case "$(uname -m)" in
    x86_64) arch=x86-64;;
    aarch64) arch=aarch64;;
    *) echo "Unsupported host architecture" >&2; exit 2;;
esac
weights=${GEN3_WEIGHTS_DIR:-$root/$model}
exec "$root/bin/gen3-chat-$arch" --model "$model" --max-ctx "$ctx" \
    --program "$root/$model/$mode-m1.g3mc.bin" --tcm "$root/$model/$mode-tcm.bin" \
    --aux "$root/$model/aux-$model-ctx$ctx.bin" --w4 "$weights/w4.bin" --meta "$weights/scale-zp.bin" \
    --tokenizer "$root/0.8B/tokenizer-qwen35.bin" --cbuf-dev "${CBUF_DEV:-$dev}" \
    --max-new-tokens "${MAX_NEW_TOKENS:-64}" --plan-mode "$mode" --mode chat "$@"
