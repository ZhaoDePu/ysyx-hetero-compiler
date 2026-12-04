#!/usr/bin/env bash
# Replay a digest-verified frozen ASIC Tile or the pinned P2C-R2 staged Tile.
set -euo pipefail
case "${1:-}" in
    asic) test "$#" -eq 3 ;;
    p2c) test "$#" -eq 6 ;;
    *) echo "usage: $0 asic FROZEN_TREE OUT | $0 p2c STAGED_TREE OUT FPGA_GIT TILE_SUMS FPGA_SUMS" >&2; exit 2 ;;
esac

repo=$(cd "$(dirname "$0")/../.." && pwd)
stage=$(realpath "$2")
out=$(realpath -m "$3")
if [[ "$out" == "$stage" || "$out" == "$stage/"* ]]; then
    echo "output must be outside the frozen tree" >&2
    exit 2
fi
mkdir -p "$out"
nice -n15 ionice -c2 -n7 env PYTHONDONTWRITEBYTECODE=1 python3 \
    "$repo/tools/c30/mailbox_fixture.py" "$out"

read_flags=()
adapter_sources=()
if [[ "$1" == p2c ]]; then
    fpga_git=$(realpath "$4")
    tile_sums=$(realpath "$5")
    fpga_sums=$(realpath "$6")
    (cd "$stage" && sha256sum -c "$tile_sums") > "$out/p2c-pin.log"
    grep -E '(/a12_gen2_fpga_banks|/z15_gen2_fw_ram|/z15_gen2_sram_2mib_uram|/z15_gen2_mul_mreg)\.sv$' \
        "$fpga_sums" > "$out/p2c-adapters.sha256"
    test "$(wc -l < "$out/p2c-adapters.sha256")" -eq 4
    while read -r digest path; do
        case "$path" in
            fpga/z15_gen2/adapt/a12_gen2_fpga_banks.sv|fpga/z15_gen2/adapt/z15_gen2_mul_mreg.sv|\
            fpga/z15_gen2/rtl/z15_gen2_sram_2mib_uram.sv|fpga/z15_gen2/rtl/z15_gen2_fw_ram.sv) ;;
            *) echo "unexpected FPGA adapter path: $path" >&2; exit 2 ;;
        esac
        mkdir -p "$out/$(dirname "$path")"
        git -C "$fpga_git" show "388faab17b6ff02cc79acf944fd26d6e666dedc8:$path" > "$out/$path"
        adapter_sources+=("$out/$path")
    done < "$out/p2c-adapters.sha256"
    (cd "$out" && sha256sum -c p2c-adapters.sha256) >> "$out/p2c-pin.log"
    read_flags=(-DC30_P2C)
else
    (cd "$stage" && sha256sum -c SHA256SUMS.txt) > "$out/asic-pin.log"
fi
(cd "$stage" && nice -n15 ionice -c2 -n7 iverilog -g2012 -DSYNTHESIS "${read_flags[@]}" \
    -s tb_c30_mailbox_tile -o "$out/mailbox-$1.vvp" -f files.f "${adapter_sources[@]}" \
    "$repo/tools/c30/mailbox_tile_tb.sv") > "$out/$1-build.log" 2>&1
cd "$out"
nice -n15 ionice -c2 -n7 vvp "mailbox-$1.vvp" | tee "$1-mailbox.log"
nice -n15 ionice -c2 -n7 vvp "mailbox-$1.vvp" +board | tee "$1-board-mailbox.log"
