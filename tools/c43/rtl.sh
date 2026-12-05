#!/usr/bin/env bash
set -euo pipefail
# FPGA source snapshot is read-only. Everything generated stays in scratch.
src=$(realpath "$1")
bundle=$(realpath "$2")
scratch=$(realpath "$3")
out=$(realpath "$4")
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "$scratch/rtl"
rtl="$scratch/rtl/z15_gen3_macro_dispatch.sv"
cp "$src/z15_gen3_macro_dispatch.sv" "$rtl"
cp "$src/tb_macro_dispatch.sv" "$scratch/rtl/upstream_tb.sv"
sha256sum "$rtl" "$scratch/rtl/upstream_tb.sv" > "$out/rtl-snapshot.sha256"
"${IVERILOG:-iverilog}" -V > "$out/iverilog-version.log" 2>&1
"${VERILATOR:-verilator}" --version > "$out/verilator-version.log" 2>&1
nice -n 15 ionice -c3 "${IVERILOG:-iverilog}" -g2012 -s tb_macro_dispatch -o "$scratch/rtl/upstream.vvp" "$rtl" "$scratch/rtl/upstream_tb.sv"
nice -n 15 ionice -c3 vvp "$scratch/rtl/upstream.vvp" > "$out/upstream-dispatch.log"
nice -n 15 ionice -c3 "${IVERILOG:-iverilog}" -g2012 -s tb_image -o "$scratch/rtl/image.vvp" "$rtl" "$root/tb_image.sv"
env OBJCACHE= nice -n 15 ionice -c3 "${VERILATOR:-verilator}" --binary --timing -j 2 -Wno-fatal   -MAKEFLAGS VM_PARALLEL_BUILDS=1 --top-module tb_image --Mdir "$scratch/rtl/vlt" "$rtl" "$root/tb_image.sv" > "$out/verilator-build.log" 2>&1
for f in "$bundle"/*/*.g3mc.bin; do
    name="$(basename "$(dirname "$f")")-$(basename "$f" .g3mc.bin)"
    python3 -B - "$f" "$scratch/rtl/$name.hex" <<'PY'
import struct,sys
from pathlib import Path
raw=Path(sys.argv[1]).read_bytes()
Path(sys.argv[2]).write_text("".join(f"{word:08x}\n" for word, in struct.iter_unpack("<I",raw)))
PY
    args=(+image="$scratch/rtl/$name.hex" +words="$(( $(stat -c %s "$f") /4 ))")
    nice -n 15 ionice -c3 vvp "$scratch/rtl/image.vvp" "${args[@]}" > "$out/rtl-$name.icarus.log"
    nice -n 15 ionice -c3 "$scratch/rtl/vlt/Vtb_image" "${args[@]}" > "$out/rtl-$name.verilator.log"
done
