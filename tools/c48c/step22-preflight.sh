#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ "$#" -gt 0 ]; then
    expected=17ed0b7fbaee6bce1ac99e8f93eeb7a9240dbe110c3d8acb3937263fa9154d06
    test "$(sha256sum -- "$1" | cut -d ' ' -f 1)" = "$expected"
fi
cd "$root"
sha256sum -c SHA256SUMS.txt
case "$(uname -m)" in
    aarch64) arch=aarch64;;
    x86_64) arch=x86-64;;
    *) echo "Unsupported client architecture" >&2; exit 2;;
esac
identity=$("$root/bin/gen3-board-$arch" --probe --uio "${GEN3_CONTROL_UIO:-/dev/uio6}")
printf '%s\n' "$identity"
case "$identity" in
    *"ABI=0x00030002 CAP_FLAGS=0x00005cbf BUILD=0x821f0f6b") ;;
    *) echo "Step 22 official MTP requires the signed P5-M2 identity." >&2; exit 2;;
esac
