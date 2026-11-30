#!/usr/bin/env bash
set -euo pipefail
# Run in a caller-owned scratch directory. Read the pinned GPU headers via git show.
gpu_repo=$1
work=$(realpath -e "$2")
here=$(cd "$(dirname "$0")" && pwd -P)
mkdir -p "$work/bin" "$work/fixtures" "$work/logs"
for hdr in valence_sc_g11.h valence_sc_g12.h; do
    git -C "$gpu_repo" show "bcaf3daa40535ed268877131b3bf88a6f172d9ed:tiny-gpu/kernels/include/$hdr" >"$work/fixtures/$hdr"
done
fixed=()
for x in {24..31}; do fixed+=("-ffixed-x$x"); done
if [[ "$(printenv C22_PORTABLE_COLLECTIVE || true)" == 1 ]]; then
    fixed+=(-DC22_PORTABLE_COLLECTIVE)
fi
cross=$(printenv C22_RISCV_PREFIX || echo riscv64-linux-gnu-)
nice -n 15 ionice -c2 -n7 "${cross}gcc" -I"$work/fixtures" -march=rv32im_zicsr -mabi=ilp32 \
    -Os -static -nostdlib -ffreestanding -fno-pic -fno-jump-tables -fno-stack-protector \
    -fstack-usage -Wl,--build-id=none,-Ttext=0x1000,-e,run,--no-relax \
    "${fixed[@]}" "$here/kernels.c" -o "$work/bin/kernels.elf"
"${cross}objcopy" -j .text -O binary "$work/bin/kernels.elf" "$work/bin/kernels.bin"
"${cross}objdump" -dr -M numeric "$work/bin/kernels.elf" >"$work/logs/kernels.dis"
test "$(wc -c <"$work/bin/kernels.bin")" -lt 12288
