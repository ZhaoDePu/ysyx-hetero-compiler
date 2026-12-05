#!/bin/bash
# Build transport-only test fixtures without touching the frozen Tile checkout.
set -euo pipefail
if [[ $# != 4 ]]; then
    echo 'usage: replay.sh p3|a15 FROZEN_SOURCE FROZEN_MANIFEST PRIVATE_BUILD' >&2
    exit 2
fi
platform=$1
src=$(realpath "$2")
manifest=$(realpath "$3")
work=$(realpath -m "$4")
repo=$(cd -- "$(dirname -- "$0")/../.." && pwd)
mkdir "$work"
(cd "$src"; sha256sum -c "$manifest") >"$work/source-sha.log"
cp -a -- "$src" "$work/rtl"
cd "$work/rtl"
svflags=(-DP3_TWO_PAGES)
cppflags=()
case "$platform" in
    p3)
        svflags+=(-DPROJECTION_FPGA)
        for file in adapt/a12_gen2_fpga_banks.sv adapt/z15_gen2_mul_mreg.sv \
            rtl/z15_gen2_fw_ram.sv rtl/z15_gen2_sram_2mib_uram.sv; do
            test -f "$src/../extras/$file"
            printf '%s\n' "$src/../extras/$file" >>files.f
        done
        ;;
    a15)
        svflags+=(-DC41_A15)
        cppflags+=(-DC41_A15)
        ;;
    *) exit 2 ;;
esac
# This Verilator reserves the legacy HDL identifier. Normalize it only in
# the disposable simulator input; the network, engines and memories are frozen.
for file in rtl/*.sv; do
    if grep -Eq '\bmailbox\b' "$file"; then sed -i 's/\<mailbox\>/mail_box/g' "$file"; fi
done
pri=(nice -n 15 ionice -c2 -n7)
"${pri[@]}" gcc -O2 -c "$repo/tools/c36/address.c" -o "$work/address.o"
"${pri[@]}" gcc -O2 -ffunction-sections -c "$repo/tools/c36/runner.c" -o "$work/runner.o"
"${pri[@]}" gcc -O2 -ffunction-sections -I"$repo/runtime" -I"$repo/tools/c25" \
    -c "$repo/tools/c30/native_ref.c" -o "$work/embed.o"
"${pri[@]}" verilator --cc --exe --build -j 2 --threads 1 -Wno-fatal \
    "${svflags[@]}" -f files.f --top-module stage_tb --Mdir "$work/obj" \
    -CFLAGS "-O3 ${cppflags[*]}" \
    -LDFLAGS "-Wl,--gc-sections $work/address.o $work/runner.o $work/embed.o" \
    "$repo/tools/c37/tile_tb.sv" "$repo/tools/c37/model_rtl.cpp" >"$work/build.log" 2>&1
