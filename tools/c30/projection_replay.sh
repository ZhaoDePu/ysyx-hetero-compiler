#!/usr/bin/env bash
set -euo pipefail

if (( $# < 6 )); then
    echo "usage: $0 {a13|p2c} RTL MANIFEST SCRATCH RESULTS CASE..." >&2
    exit 2
fi

mode=$1
rtl=$(realpath "$2")
manifest=$(realpath "$3")
scratch=$(realpath -m "$4")
results=$(realpath -m "$5")
shift 5
workspace=$(cd "$(dirname "$0")/../.." && pwd)
source_copy="$scratch/$mode-src"
build="$scratch/$mode-obj"
mkdir -p "$scratch" "$results"
if [[ -e "$source_copy" || -e "$build" ]]; then
    echo "Use fresh scratch for each set of source hashes" >&2
    exit 2
fi

(cd "$rtl" && sha256sum -c "$manifest") >"$results/$mode-src-sha.log"
cp -a "$rtl" "$source_copy"
priority=(nice -n15 ionice -c2 -n7)
options=()
extra=()
boot=put
case "$mode" in
    a13) ;;
    p2c)
        : "${P2C_EXTRA_ROOT:?absolute P2C source workspace required}"
        : "${P2C_EXTRA_MANIFEST:?P2C build-sources.sha256 required}"
        grep -E '/(z15_gen2_sram_2mib_uram|z15_gen2_fw_ram|a12_gen2_fpga_banks|z15_gen2_mul_mreg)\.sv$' \
            "$P2C_EXTRA_MANIFEST" >"$scratch/p2c-extra.sha256"
        [[ $(wc -l <"$scratch/p2c-extra.sha256") == 4 ]]
        (cd "$P2C_EXTRA_ROOT" && sha256sum -c "$scratch/p2c-extra.sha256") \
            >"$results/p2c-extra-sha.log"
        while read -r hash file; do
            target="rtl/${file##*/}"
            cp "$P2C_EXTRA_ROOT/$file" "$source_copy/$target"
            extra+=("$target")
        done <"$scratch/p2c-extra.sha256"
        options=(-DPROJECTION_FPGA)
        boot=fw
        ;;
    *) exit 2 ;;
esac

# Verilator reserves "mailbox". Rename the legacy net and port consistently
# in the isolated copy. Original source identities were checked above.
python3 - "$source_copy" >"$results/$mode-compat.log" <<'PY'
from pathlib import Path
import re
import sys

for path in sorted(Path(sys.argv[1]).rglob("*")):
    if path.suffix in (".v", ".sv"):
        text, changes = re.subn(r"\bmailbox\b", "legacy_net_mailbox", path.read_text())
        if changes:
            print(path.name, changes)
            path.write_text(text)
PY

(cd "$source_copy" && "${priority[@]}" verilator --cc --exe --build -j 2 -DSYNTHESIS \
    "${options[@]}" -Wno-fatal --top-module projection_tb --Mdir "$build" -CFLAGS '-O2' \
    -f files.f "${extra[@]}" "$workspace/tools/c30/projection_tb.sv" \
    "$workspace/tools/c30/projection_sim.cpp") >"$results/$mode-build.log" 2>&1

for vector do
    name=$(basename "$vector")
    read -ra geometry < <(python3 - "$vector/case.json" <<'PYTHON'
import json
from pathlib import Path
import sys

case = json.loads(Path(sys.argv[1]).read_text())
fields = ("ld0", "ld1", "st", "tc", "vc", "sc", "net", "output_offset")
print(*(case.get(field, 0) for field in fields))
PYTHON
)
    "${priority[@]}" "$build/Vprojection_tb" "$vector" "$scratch/$mode-$name.bin" \
        "${PROJECTION_RTT_CYCLES:-80}" "${PROJECTION_SERIALIZE:-0}" "$boot" "${geometry[@]}" \
        >"$results/$mode-$name.json" 2>"$results/$mode-$name.err"
    cmp "$scratch/$mode-$name.bin" "$vector/ddr_expected.bin"
done
