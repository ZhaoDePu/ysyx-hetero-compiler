#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ "$#" -ne 1 ]; then
    echo "usage: step24-preflight.sh /path/to/z15_gen3_p6a.bit.bin" >&2
    exit 2
fi
expected=248bfae850cffddaf2e36b7b125ada8288ed1aa16f4bffa76afa92cf72985a05
test "$(sha256sum -- "$1" | cut -d ' ' -f 1)" = "$expected" || {
    echo "P6A signed bitstream SHA-256 mismatch" >&2
    exit 1
}
cd "$root"
sha256sum -c SHA256SUMS.txt
case "$(uname -m)" in
    x86_64) arch=x86-64;;
    aarch64) arch=aarch64;;
    *) echo "Unsupported client architecture" >&2; exit 2;;
esac
identity=$("$root/bin/gen3-board-$arch" --probe --uio "${GEN3_CONTROL_UIO:-/dev/uio6}")
printf '%s\n' "$identity"
case "$identity" in
    "MAGIC=0x5a313547 ABI=0x00030002 CAP_FLAGS=0x0000dcbf BUILD=0x1d307077") ;;
    *) echo "Step 24 requires ABI 0x00030002, CAP_FLAGS 0x0000dcbf and BUILD_ID 0x1d307077" >&2; exit 2;;
esac
