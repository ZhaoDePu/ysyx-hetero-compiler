#!/usr/bin/env bash
# C28 frozen Wave4D replay plus 4 KiB-aligned 32/64 KiB superblocks.
set -euo pipefail
if [[ $# -ne 6 ]]; then
    echo 'usage: tma_replay.sh WAVE4_HANDOFF WAVE4D_HANDOFF C27_VECTORS SUPERBLOCKS NEW_SCRATCH OUTPUT' >&2
    exit 2
fi
v1=$(realpath "$1"); v2=$(realpath "$2"); vectors=$(realpath "$3")
blocks=$(realpath "$4"); scratch=$(realpath -m "$5"); out=$(realpath -m "$6")
[[ ! -e "$scratch" ]] || { echo "scratch already exists" >&2; exit 2; }
mkdir -p "$scratch" "$out"
cd "$(dirname "$0")/../.."
export LC_ALL=C TMPDIR="$scratch" PYTHONDONTWRITEBYTECODE=1
low=(nice -n 15 ionice -c2 -n7)
(cd "$v1" && sha256sum -c SHA256SUMS.txt) >"$out/v1-handoff.log"
(cd "$v2" && sha256sum -c SHA256SUMS.txt) >"$out/v2-handoff.log"
printf '%s  %s\n' \
    33d5ad8653c21d5e52ac783531d4565feff3ff269d2acc024b527543b516bb04 "$v1/SHA256SUMS.txt" \
    3266ff120762e3ca1faf631dc687e9e64e0fac4c2482ec1acfa5a259b5f4b259 "$v2/SHA256SUMS.txt" | sha256sum -c >"$out/pinned-handoffs.log"
(cd "$vectors" && find . -type f -print0 | sort -z | xargs -0 sha256sum) >"$out/c27-rtl-vectors-sha.txt"
rtl=("$v1/rtl/a12_vq.sv" "$v2/rtl/"{a12_tma_engine,a12_tma,a12_tma_walk}.sv)
"${low[@]}" iverilog -g2012 -s tb_c28_tma -D TMA_V2 -o "$scratch/fuzz.vvp" \
    tools/c28/tma_axi_tb.sv "${rtl[@]}" >"$out/build.log" 2>&1
for seed in {0..47}; do "${low[@]}" vvp "$scratch/fuzz.vvp" "+vectors=$vectors/$seed"; done >"$out/v2-rtl.log"
"${low[@]}" vvp "$scratch/fuzz.vvp" +negative >"$out/v2-negative.log"
"${low[@]}" vvp "$scratch/fuzz.vvp" +epoch >"$out/v2-epoch.log"
python3 -B - "$scratch/aligned.sv" <<'PY'
from pathlib import Path
import sys

bench = Path("tools/c28/tma_axi_tb.sv").read_text()
for old, new in (
    ("shard[0:511]", "shard[0:1023]"),
    ("beats>512", "beats>1024"),
    ("// A tiny real fragment crosses an AXI 4 KiB boundary to exercise the burst splitter.\n        probe_addr=62;",
     "// C29 starts from the exact 4 KiB-aligned transfer boundary.\n        probe_addr=0;"),
    ("2: issue_cmd(0,probe_addr,0,beats,1,0,0,0,0,0,0);",
     """2: if ($test$plusargs("dual")) begin
             issue_cmd(0,probe_addr,0,beats/2,1,0,0,0,0,0,0);
             issue_cmd(1,probe_addr+beats/2,beats/2,beats/2,1,0,0,0,0,0,0);
           end else issue_cmd(0,probe_addr,0,beats,1,0,0,0,0,0,0);"""),
):
    if bench.count(old) != 1:
        raise SystemExit(f"frozen C28 bench no longer contains one anchor {old!r}")
    bench = bench.replace(old, new)
Path(sys.argv[1]).write_text(bench)
PY
"${low[@]}" iverilog -g2012 -s tb_c28_tma -D TMA_V2 -P tb_c28_tma.DROWS=2048 -P tb_c28_tma.SROWS=2048 \
    -o "$scratch/aligned.vvp" "$scratch/aligned.sv" "${rtl[@]}" >>"$out/build.log" 2>&1
for kib in 32 64; do
    shard="$blocks/first-${kib}k.hex"
    [[ $(wc -l < "$shard") -eq $((kib * 16)) ]]
    for spec in read-solo read-dual write write-credit-gap; do
        flags=()
        case $spec in
            read-solo) mode=2 ;;
            read-dual) mode=2; flags=(+dual) ;;
            write) mode=3 ;;
            write-credit-gap) mode=3; flags=(+bond-gap) ;;
        esac
        "${low[@]}" vvp "$scratch/aligned.vvp" "+bench=$mode" "+shard=$shard" \
            "+beats=$((kib * 16))" "${flags[@]}" >"$out/$kib-kib-$spec.log"
    done
done
python3 -B -m tools.c29.tma_blocks summarize "$out"
