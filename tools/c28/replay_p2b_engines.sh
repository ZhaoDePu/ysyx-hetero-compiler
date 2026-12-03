#!/usr/bin/env bash
set -euo pipefail
[[ $# -eq 3 ]] || { echo 'usage: replay_p2b_engines.sh STAGED_P2B ENGINE_JSON_DIR NEW_OUTPUT' >&2; exit 2; }
p2b=$(realpath "$1")
engine=$(realpath "$2")
test ! -e "$3"
mkdir "$3"
out=$(realpath "$3")
cd "$(dirname "$0")/../.."
export TMPDIR="$out" PYTHONDONTWRITEBYTECODE=1
prio=(nice -n 15 ionice -c2 -n7)
for f in "$engine"/{tc,vc,tc-representative,vc-representative}.json; do
  python3 -B -m tools.c28.engine_replay "$f" "$out/vectors"
done
mapfile -t files < <(sed 's/\r$//;s|^|'"$p2b"'/|' "$p2b/files.f")
"${prio[@]}" iverilog -g2012 -DSYNTHESIS -s tb_c28_engine -o "$out/engines.vvp" \
  "${files[@]}" tools/c28/engine_replay.sv >"$out/build.log" 2>&1
for f in "$out"/vectors/*.vec; do
  echo "${f##*/}"
  "${prio[@]}" timeout 60 vvp "$out/engines.vvp" "+input=$f"
done > "$out/rtl.log" 2>&1
test "$(grep -c '^C28_ENGINE_STANDALONE_PASS' "$out/rtl.log")" -eq 26
