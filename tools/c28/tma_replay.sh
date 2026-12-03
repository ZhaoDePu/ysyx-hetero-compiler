
#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 6 ]]; then
  echo "usage: bash tools/c28/tma_replay.sh V1_HANDOFF V2_HANDOFF C27_RTL_VECTORS C26_SHARD SCRATCH OUTPUT" >&2
  exit 2
fi
v1=$(realpath "$1")
v2=$(realpath "$2")
vectors=$(realpath "$3")
shard=$(realpath "$4")
work=$(realpath -m "$5")
out=$(realpath -m "$6")
[[ ! -e "$work" && ! -e "$out" ]] || { echo "Scratch and output must be new directories" >&2; exit 2; }
mkdir -p "$work" "$out"
cd "$(dirname "$0")/../.."
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1
low=(nice -n15 ionice -c2 -n7)

(cd "$v1" && sha256sum -c SHA256SUMS.txt) >"$out/handoff-v1-sha.log"
(cd "$v2" && sha256sum -c SHA256SUMS.txt) >"$out/handoff-v2-sha.log"
(cd "$vectors" && find . -type f -print0 | sort -z | xargs -0 sha256sum) >"$out/c27-rtl-vectors-sha.txt"
python3 -B -m tools.c28.tma_check prepare "$shard" "$out"
read_beats=$(wc -l < "$out/read-shard.hex")
write_beats=$(wc -l < "$out/write-shard.hex")

for version in 1 2; do
  if (( version == 1 )); then
    macro=()
    rtl="$v1/rtl"
  else
    macro=(-D TMA_V2)
    rtl="$v2/rtl"
  fi
  sources=(tools/c28/tma_axi_tb.sv "$v1/rtl/a12_vq.sv" "$rtl"/{a12_tma_engine,a12_tma,a12_tma_walk}.sv)
  "${low[@]}" iverilog -g2012 -s tb_c28_tma "${macro[@]}" -o "$work/fuzz.vvp" "${sources[@]}" >"$out/v$version-build.log" 2>&1
  for seed in {0..47}; do
    "${low[@]}" vvp "$work/fuzz.vvp" "+vectors=$vectors/$seed"
  done >"$out/v$version-rtl.log"
  "${low[@]}" vvp "$work/fuzz.vvp" +negative >"$out/v$version-negative.log"
  "${low[@]}" vvp "$work/fuzz.vvp" +epoch >"$out/v$version-epoch.log"
  "${low[@]}" iverilog -g2012 -s tb_c28_tma -P tb_c28_tma.DROWS=16384 -P tb_c28_tma.SROWS=16384 \
    "${macro[@]}" -o "$work/perf.vvp" "${sources[@]}" >>"$out/v$version-build.log" 2>&1
  {
    "${low[@]}" vvp "$work/perf.vvp" +bench=0
    "${low[@]}" vvp "$work/perf.vvp" +bench=1
    "${low[@]}" vvp "$work/fuzz.vvp" +bench=2 "+shard=$out/read-shard.hex" "+beats=$read_beats"
    "${low[@]}" vvp "$work/fuzz.vvp" +bench=3 "+shard=$out/write-shard.hex" "+beats=$write_beats"
    if (( version == 2 )); then
      "${low[@]}" vvp "$work/perf.vvp" +bench=1 +bond-gap
    fi
  } >"$out/v$version-perf.log"
done
python3 -B -m tools.c28.tma_check summarize "$out" "$v1" "$v2"
