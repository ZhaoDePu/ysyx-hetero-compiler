#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$root"
sha256sum -c SHA256SUMS.txt
tmp=$(mktemp -d "${TMPDIR:-/tmp}/valence-c44-selftest.XXXXXX")
trap 'rm -f "$tmp/host-test"; rmdir "$tmp"' EXIT HUP INT TERM
"${CC:-cc}" -std=c99 -O2 -Wall -Wextra -Werror source/runtime/gen3/host.c \
  source/runtime/gen3_v32/board.c source/runtime/gen3_v32/selftest.c -o "$tmp/host-test"
for m in 0.8B 2B; do
    "$tmp/host-test" "$m/dual-m1.g3mc.bin" "$m/dual-m2.g3mc.bin" \
     "$m/dual-m3.g3mc.bin" "$m/dual-m4.g3mc.bin" "variants/$m/dual-m1-fp16.g3mc.bin"
done
