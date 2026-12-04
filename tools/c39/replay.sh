#!/bin/bash
# Run the single-START image on a private copy of the signed P3-M4 Tile.
set -euo pipefail
if test "$#" -ne 7; then
  echo "usage: replay.sh STAGE EXTRAS STAGED_SHA256 CASE WEIGHTS DDR_BASE PRIVATE_BUILD" >&2
  exit 2
fi
source=$(realpath "$1")
extras=$(realpath "$2")
manifest=$(realpath "$3")
case_dir=$(realpath "$4")
weights=$(realpath "$5")
base=$6
work=$(realpath -m "$7")
repo=$(cd -- "$(dirname -- "$0")/../.." && pwd)
mkdir "$work"
(cd "$source" && sha256sum -c "$manifest") >"$work/source-sha.log"
cp -a "$source" "$work/rtl"
cd "$work/rtl"
for file in adapt/a12_gen2_fpga_banks.sv adapt/z15_gen2_mul_mreg.sv \
    rtl/z15_gen2_fw_ram.sv rtl/z15_gen2_sram_2mib_uram.sv; do
    test -f "$extras/$file"
    printf '%s\n' "$extras/$file" >> files.f
done
for file in rtl/*.sv; do
    # The public HDL uses 'mailbox' as an identifier. Verilator reserves it.
    # Rename only that lexical token in the temporary input copy.
    if grep -Eq '\bmailbox\b' "$file"; then sed -i 's/\<mailbox\>/mail_box/g' "$file"; fi
done
pri="nice -n 15 ionice -c2 -n7"
$pri gcc -O2 -c "$repo/tools/c36/address.c" -o "$work/address.o"
$pri gcc -O2 -ffunction-sections -c "$repo/tools/c36/runner.c" -o "$work/runner.o"
$pri gcc -O2 -ffunction-sections -I"$repo/runtime" -I"$repo/tools/c25" \
  -c "$repo/tools/c30/native_ref.c" -o "$work/embed.o"
$pri verilator --cc --exe --build -j 2 --threads 1 -Wno-fatal \
  -DPROJECTION_FPGA -DP3_TWO_PAGES -f files.f --top-module stage_tb --Mdir "$work/obj" \
  -CFLAGS "-O3 -I$repo/tools/c37" -LDFLAGS "-Wl,--gc-sections $work/address.o $work/runner.o $work/embed.o" \
  "$C39_PROBES/tile_tb.sv" "$C39_PROBES/model_rtl.cpp" >"$work/build.log" 2>&1
$pri "$work/obj/Vstage_tb" "$case_dir" "$weights" "$base" >"$work/rtl.jsonl" 2>"$work/rtl.err"
