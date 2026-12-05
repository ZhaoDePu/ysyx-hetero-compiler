#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$root"
sha256sum -c SHA256SUMS.txt
tmp=$(mktemp -d "${TMPDIR:-/tmp}/valence-c43-selftest.XXXXXX")
trap 'rm -f "$tmp/host-selftest" "$tmp/gen3-host"; rmdir "$tmp"' EXIT HUP INT TERM
cc=${CC:-cc}
"$cc" -std=c99 -O2 -Wall -Wextra -Werror source/runtime/gen3/host.c \
   source/runtime/gen3/selftest.c -o "$tmp/host-selftest"
"$cc" -std=c99 -O2 -Wall -Wextra -Werror source/runtime/gen3/host.c \
   source/runtime/gen3/main.c -o "$tmp/gen3-host"
for model in 0.8B 2B; do
    "$tmp/host-selftest" "$model/dual-m1.g3mc.bin" "$model/dual-m2.g3mc.bin" \
      "$model/dual-m3.g3mc.bin" "$model/dual-m4.g3mc.bin"
    for program in "$model"/single-m?.g3mc.bin; do
        "$tmp/gen3-host" "$program" 0x7ff
    done
done
"$tmp/gen3-host" variants/m1-fp16.g3mc.bin 0xfff --two-stage-fp16
if "$tmp/gen3-host" variants/m1-fp16.g3mc.bin 0xfbf --two-stage-fp16 2>/dev/null; then
    echo "FP16 template accepted without advertised capability" >&2
    exit 1
fi
