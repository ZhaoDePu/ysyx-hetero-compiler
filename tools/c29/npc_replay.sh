#!/usr/bin/env bash
set -euo pipefail
if (( $# != 6 )); then
  echo 'usage: npc_replay.sh WAVE4 WAVE4C_VQ FPGA_CHECKOUT C28_ARCHIVE NEW_TMP NEW_OUT' >&2
  exit 2
fi
wave4=$(realpath "$1"); vq=$(realpath "$2"); fpga=$(realpath "$3"); c28=$(realpath "$4")
mkdir "$5" "$6"
s=$(realpath "$5"); out=$(realpath "$6")
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TMPDIR="$s"
prio=(nice -n 15 ionice -c2 -n7)
fpga_sha=cf1a1f9b87965975bd5365d98d1f61f5e7569c52
test "$(sha256sum "$wave4/SHA256SUMS.txt" | cut -d' ' -f1)" = 33d5ad8653c21d5e52ac783531d4565feff3ff269d2acc024b527543b516bb04
test "$(sha256sum "$vq/SHA256SUMS.txt" | cut -d' ' -f1)" = 5db4769aea290ddf31cf4c1e9c4ad8604fb514cd7660abb3628dd771d4bd29e9
(cd "$wave4" && sha256sum -c SHA256SUMS.txt) >"$out/wave4-sha.log"
(cd "$vq" && sha256sum -c SHA256SUMS.txt) >"$out/wave4c-sha.log"
git -C "$fpga" show "$fpga_sha":fpga/z15_gen2/rtl/z15_gen2_fw_ram.sv >"$s/z15_gen2_fw_ram.sv"
git -C "$fpga" show "$fpga_sha":fpga/z15_gen2/p2/normalize-vq.py >"$s/normalize-vq.py"
cp "$vq/a12_vq.sv" "$s/a12_vq.sv"
python3 -B "$s/normalize-vq.py" "$s/a12_vq.sv"
mapfile -t base < <(sed 's/\r$//;s|^|'"$wave4"'/|' "$wave4/files.f")
mapfile -t p2b < <(sed 's/\r$//' "$wave4/files.f" | grep -vx 'rtl/a12_vq.sv' | sed 's|^|'"$wave4"'/|')
"${prio[@]}" python3 -B -m tools.c29.npc_bench make "$s/probes" "$c28"
"${prio[@]}" iverilog -g2012 -DSYNTHESIS -s tb_c29_npc -o "$s/p2b-npc.vvp" \
  "${p2b[@]}" "$s/a12_vq.sv" "$s/z15_gen2_fw_ram.sv" tools/c29/npc_measure.sv >"$out/npc-build.log" 2>&1
mkdir "$out/npc-logs"
for label in legacy-empty legacy-single legacy-projection generic-empty generic-single generic-projection hot-projection reg-only; do
  case_dir="$s/probes/$label"
  read -r pushes words < <(python3 -c 'import json,sys;x=json.load(open(sys.argv[1]));print(x["pushes"],x["words"])' "$case_dir/geometry.json")
  opts=()
  if [[ $label == hot-* ]]; then opts+=(+twice +no-tcm-lw); fi
  "${prio[@]}" timeout 100 vvp "$s/p2b-npc.vvp" "+rom=$case_dir/npc.hex" "+oracle=$case_dir/oracle.hex" \
    "+pushes=$pushes" "+words=$words" "${opts[@]}" >"$out/npc-logs/$label.log"
  grep '^C29_NPC_PASS' "$out/npc-logs/$label.log"
done
python3 -B -m tools.c29.npc_bench summarize "$s/probes" "$out/npc-logs"
cp "$s/probes"/{npc-metrics.json,hot-static.json,projection_hot.S} "$out/"
"${prio[@]}" gcc -std=c99 -O2 -Wall -Wextra -Werror tools/c28/engine_tc_oracle.c -o "$s/tc-oracle"
"${prio[@]}" python3 -B -m tools.c29.npc_tile "$c28" "$s/tile" "$s/tc-oracle"
"${prio[@]}" iverilog -g2012 -DSYNTHESIS -s tb_ladder -o "$s/tile.vvp" \
  "${base[@]}" tools/c28/tb_ladder.sv >"$out/tile-build.log" 2>&1
mkdir "$out/tile-logs"
for mode in legacy generic hot; do
 for policy in parallel serialize; do
   opts=()
   if [[ $policy == serialize ]]; then opts+=(+serial); fi
   "${prio[@]}" timeout 180 vvp "$s/tile.vvp" "+case=$s/tile/$mode" "${opts[@]}" >"$out/tile-logs/$mode-$policy.log"
   grep '^C28_LADDER_PASS' "$out/tile-logs/$mode-$policy.log"
 done
done
cp "$s/tile"/{integrated.json,integrated_hot.S,tc-m1-gold.bin} "$out/"
