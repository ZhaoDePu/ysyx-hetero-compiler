#!/usr/bin/env bash
# Replay C28 engine golden vectors from a verified latest handoff and the C26 archive.
set -euo pipefail
[[ $# -eq 4 ]] || { echo "usage: engine_verify.sh HANDOFF C26_ARCHIVE NEW_SCRATCH NEW_OUTPUT" >&2; exit 2; }
root=$(cd "$(dirname "$0")/../.." && pwd)
hw=$(realpath "$1")
c26=$(realpath "$2")
mkdir "$3" "$4"
scratch=$(realpath "$3")
out=$(realpath "$4")
cd "$root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
(cd "$hw" && sha256sum -c SHA256SUMS.txt) > "$out/latest-check.log"
orig="$c26/kit/vectors/2B/f1"
low=(nice -n15 ionice -c3)
flags=(-std=c99 -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math)
"${low[@]}" python3 -B "$hw/test/gen_vc_sfu.py" "$scratch"
cmp "$scratch/a12_vc_coeff_pkg.sv" "$hw/rtl/a12_vc_coeff_pkg.sv"
"${low[@]}" gcc "${flags[@]}" tools/c28/engine_tc_oracle.c -o "$scratch/tc-oracle"
"${low[@]}" gcc "${flags[@]}" -I"$scratch" "$hw/test/vc_golden.c" -o "$scratch/vc-golden"
"${low[@]}" gcc "${flags[@]}" -I"$scratch" -I"$hw/test" -shared -fPIC tools/c26/vc_oracle.c -o "$scratch/vc-oracle.so"
(cd "$scratch" && "${low[@]}" ./vc-golden)
"${low[@]}" python3 -B -m tools.c28.engine_tc "$orig" "$scratch/tc-synth" "$out" "$scratch/tc-oracle"
"${low[@]}" python3 -B -m tools.c28.engine_tc --representative "$orig" "$scratch/tc-synth" "$out" "$scratch/tc-oracle"
"${low[@]}" python3 -B -m tools.c28.engine_vc "$scratch/vc_macro.vec" "$orig" "$scratch/vc-oracle.so" "$out"
for f in "$out"/{tc,vc,tc-representative,vc-representative}.json; do
  python3 -B -m tools.c28.engine_replay "$f" "$scratch/replay"
done
mapfile -t sources < <(sed 's/\r$//;s|^|'"$hw"'/|' "$hw/files.f")
"${low[@]}" iverilog -g2012 -DSYNTHESIS -s tb_c28_engine -o "$scratch/engines.vvp" \
  "${sources[@]}" tools/c28/engine_replay.sv >"$out/engine-build.log" 2>&1
for f in "$scratch"/replay/*.vec; do
  echo "${f##*/}"
  "${low[@]}" timeout 45 vvp "$scratch/engines.vvp" "+input=$f"
done >"$out/engine-standalone.log" 2>&1
test "$(grep -c '^C28_ENGINE_STANDALONE_PASS' "$out/engine-standalone.log")" -eq 26
echo 'C28 standalone frozen TC/VC adapters: 26/26'
