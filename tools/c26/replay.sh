#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$1" && pwd)
vectors=$(cd "$2" && pwd)
scratch=$(mkdir -p "$3"; cd "$3" && pwd)
tc_bench=$(realpath "$4")
cd "$scratch"
cp "$root/microcode/"* "$root/test/sc_full.hex" .
cp "$root/test/tb_wave4_full_chain.sv" .
mapfile -t sources < <(sed 's/\r$//;s|^|'"$root"'/|' "$root/files.f")
iverilog -g2012 -I. -DSYNTHESIS -s tb_wave4_full_chain -o simv "${sources[@]}" tb_wave4_full_chain.sv
p="$root/rtl"
iverilog -g2012 -s tb_tc_pack -o tc.vvp "$p/zu15eg_dot_pair.sv" "$p"/a12_tc_{scale,unpack,pe_array,core,wave1}.sv "$tc_bench"
iverilog -g2012 -I. -DSYNTHESIS -s tb_q35_vc -o add.vvp "${sources[@]}" "$(dirname "$tc_bench")/tb_q35_vc.sv"
for case in "$vectors"/*/*/; do
  if [ -f "$case/vc_macro.vec.gz" ]; then
    gzip -dc "$case/vc_macro.vec.gz" > vc_macro.vec
  elif [ -f "$case/vc_macro.vec" ]; then
    cp "$case/vc_macro.vec" vc_macro.vec
  else
    continue
  fi
  printf '%s\n' "$case"
  timeout 240 vvp simv +FORMAT=3 +FOLD +SERIAL
  for tile in "$case"/*/; do
    test -f "$tile/metadata.txt" || continue
    timeout 60 vvp tc.vvp "+vectors=$tile"
  done
  for macro in "$case"/extensions/*/; do
    read -r mode start <"$macro/mode.txt"
    timeout 60 vvp add.vvp "+vectors=$macro" "+mode=$mode" "+entry=$start"
  done
done
