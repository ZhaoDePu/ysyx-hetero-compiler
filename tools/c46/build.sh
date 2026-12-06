#!/bin/sh
set -eu
export LC_ALL=C
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
out=$(realpath -m "$1")
cd "$root"
sh tools/c45/build.sh "$out"
for arch in x86-64 aarch64; do
    if [ "$arch" = aarch64 ]; then
        cc=${CC_AARCH64:-/opt/Xilinx/SDK/2018.3/gnu/aarch64/lin/aarch64-linux/bin/aarch64-linux-gnu-gcc}
    else
        cc=${CC:-cc}
    fi
    "$cc" -std=c99 -O2 -ffp-contract=off -Wall -Wextra -Werror \
        runtime/gen3_v32/linux.c runtime/gen3_v32/board.c runtime/gen3_v32/pfx.c runtime/gen3/host.c \
        -o "$out/gen3-board-$arch"
done
readelf -h "$out/gen3-board-aarch64" | grep AArch64
test "$(readelf -d "$out/gen3-board-aarch64" | awk '/NEEDED/{print $NF}')" = '[libc.so.6]'
