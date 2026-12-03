#!/usr/bin/env bash
set -euo pipefail
if (( $# != 3 )); then
  echo 'usage: bash tools/c28/replay_ladder.sh FROZEN_LATEST LADDER NEW_OUTPUT' >&2
  exit 2
fi
handoff=$(realpath "$1")
cases=$(realpath "$2")
test ! -e "$3"
mkdir "$3"
out=$(realpath "$3")
cd "$(dirname "$0")/../.."
export TMPDIR="$out"
prio=(nice -n 15 ionice -c2 -n7)
(cd "$handoff" && sha256sum -c SHA256SUMS.txt) >"$out/handoff.log"
mapfile -t files < <(sed 's/\r$//;s|^|'"$handoff"'/|' "$handoff/files.f")
"${prio[@]}" iverilog -g2012 -DSYNTHESIS -I"$handoff/microcode" -s tb_ladder -o "$out/replay.vvp" \
  "${files[@]}" tools/c28/tb_ladder.sv >"$out/build.log" 2>&1
for path in "$cases"/*/; do
  [[ -s "$path/case.json" ]] || continue
  name=$(basename "$path")
  for mode in parallel serial; do
    args=()
    if [[ $mode == serial ]]; then args+=(+serial); fi
    log="$out/$name.$mode.log"
    "${prio[@]}" timeout 180 vvp "$out/replay.vvp" "+case=$path" "${args[@]}" >"$log" 2>&1
    grep '^C28_LADDER_PASS' "$log"
  done
done
