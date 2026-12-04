#!/bin/sh
set -eu
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
    printf 'usage: %s W4.bin /dev/uioX [steps 1..8]\n' "$0" >&2
    exit 2
fi
kit=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
weight=$(realpath "$1")
uio=$2
steps=1
if [ "$#" -eq 3 ]; then steps=$3; fi
case "$steps" in 1|2|3|4|5|6|7|8) ;; *) exit 2 ;; esac
(cd "$kit" && sha256sum -c SHA256SUMS.txt)
printf '%s  %s\n' 'f1db7394fda4da6b0e35a4f49ded84e1cfbf39a9d3384d6f7659d6bac329c887' "$weight" | sha256sum -c -
demos=/media/sd-mmcblk0p2/demos
if [ -n "${VALENCE_DEMOS:-}" ]; then demos=$VALENCE_DEMOS; fi
exec 4<"$demos/z15-step17-runner/runner.lock"
exec 3<"$demos/valence-c19/step15.lock"
exec 5<"$demos/valence-cbuf-driver/accelerator.lock"
for lock in 4 3 5; do
    if command -v flock >/dev/null 2>&1; then flock -n "$lock"
    else busybox flock -n "$lock"; fi
done
if grep -q '^valence_cbuf ' /proc/modules; then
    printf 'valence_cbuf owns the DDR pool\n' >&2
    exit 1
fi
exec "$kit/bin/valence_gen2_e2e" --stages "$kit/stages" --weights "$weight" \
    --uio "$uio" --ddr-base 0x40000000 --ddr-size 0x20000000 \
    --clk-hz 149975887 --steps "$steps"
