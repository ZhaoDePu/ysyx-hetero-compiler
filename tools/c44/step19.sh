#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ "$#" -lt 3 ]; then
    echo 'usage: step19.sh {0.8B|2B} W_IMAGE_DIR TOKEN [STEPS] [gen3-board options]' >&2
    exit 2
fi
model=$1 weights=$(CDPATH= cd -- "$2" && pwd) token=$3
cd "$root"
shift 3
steps=1
case ${1:-} in ''|--*) ;; *) steps=$1; shift;; esac
case "$model" in 0.8B|2B) ;; *) exit 2;; esac
sha256sum --quiet -c SHA256SUMS.txt
(cd "$weights" && sha256sum --quiet -c "$root/$model/WEIGHTS.sha256")
: "${BOND_UIO:?Set BOND_UIO to the board release's mapped 1 MiB Bond input aperture}"
uio=${CONTROL_UIO:-/dev/uio1}
case $(uname -m) in aarch64) exe="$root/bin/gen3-board-aarch64";; x86_64) exe="$root/bin/gen3-board-x86-64";; *) exit 2;; esac
probe=$("$exe" --probe --uio "$uio")
printf '%s\n' "$probe"
caps=$(printf '%s\n' "$probe" | sed -n 's/.*CAP_FLAGS=\(0x[[:xdigit:]]*\).*/\1/p')
[ -n "$caps" ]
mode=single
if [ $((caps & 2048)) -ne 0 ]; then mode=dual; fi
m=${MTP_M:-1}
case "$m" in 1|2|3|4) ;; *) exit 2;; esac
program="$root/$model/$mode-m$m.g3mc.bin"
if [ -n "${FP16_HEAD:-}" ]; then
    program="$root/variants/$model/$mode-m$m-fp16.g3mc.bin"
    set -- --two-stage-fp16 "$FP16_HEAD" "$@"
fi
if [ "$m" -gt 1 ]; then
    : "${DRAFT_TOKENS:?Set DRAFT_TOKENS to one M-1-token row per verification round}"
    set -- --drafts "$DRAFT_TOKENS" "$@"
fi
exec "$exe" --uio "$uio" --bond-uio "$BOND_UIO" --program "$program" \
  --tcm "$root/$model/$mode-tcm.bin" --w4 "$weights/w4.bin" --meta "$weights/scale-zp.bin" \
  --aux "$root/$model/aux-$model.bin" --token "$token" --steps "$steps" "$@"
