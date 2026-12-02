#!/bin/bash
# Read Stage0 handoff; write only into the caller's scratch.
set -euo pipefail
stage0="$1"
kit="$2"
scratch="$3"
p="$stage0/rtl"
here="$kit/rtl-tests"
mkdir -p "$scratch"
cmd=(nice -n 15 ionice -c2 -n7)
"${cmd[@]}" iverilog -g2012 -s tb_pv_split -o "$scratch/tc.vvp" \
  "$p/zu15eg_dot_pair.sv" "$p"/a12_tc_{scale,unpack,pe_array,core,wave1}.sv "$here/tb_pv_split.sv"
for x in "$kit"/tc/*; do
  printf '%s ' "${x##*/}"
  "${cmd[@]}" vvp "$scratch/tc.vvp" "+vectors=$x" | sed -n '1p'
done
vc=("$p"/a12_vc_{fp_pkg,coeff_pkg,sfu,exec,store,topk,wave2}.sv)
"${cmd[@]}" iverilog -g2012 -s tb_pv_split_vc -o "$scratch/vc.vvp" "${vc[@]}" "$here/tb_pv_split_vc.sv"
for x in "$kit"/vc/{byte-boundaries,random-ties,zeros}; do
  printf '%s ' "${x##*/}"
  "${cmd[@]}" vvp "$scratch/vc.vvp" "+vectors=$x" | sed -n '1p'
done
"${cmd[@]}" iverilog -g2012 -s tb_pv_correct_vc -o "$scratch/vc-correct.vvp" "${vc[@]}" "$here/tb_pv_correct_vc.sv"
"${cmd[@]}" vvp "$scratch/vc-correct.vvp" "+vectors=$kit/vc/correct" | sed -n '1p'
"${cmd[@]}" iverilog -g2012 -s tb_tc_pack -o "$scratch/weights.vvp" \
  "$p/zu15eg_dot_pair.sv" "$p"/a12_tc_{scale,unpack,pe_array,core,wave1}.sv "$here/tb_tc_pack.sv"
for x in "$kit"/calibrated-tc/*/*/; do
  [ -d "$x" ] || continue
  printf '%s ' "${x#"$kit"/calibrated-tc/}"
  "${cmd[@]}" vvp "$scratch/weights.vvp" "+vectors=$x" | sed -n '1p'
done
