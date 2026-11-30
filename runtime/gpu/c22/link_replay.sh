#!/usr/bin/env bash
set -euo pipefail
handoff=$(realpath -e "$1")
work=$(realpath -e "$2")
gpu_repo=$(realpath -e "$3")
here=$(cd "$(dirname "$0")" && pwd -P)
revision=bcaf3daa40535ed268877131b3bf88a6f172d9ed
for f in valence_g10_sfu.sv valence_g12_sfu_coeff.svh; do
    git -C "$gpu_repo" show "$revision:tiny-gpu/src/$f" >"$work/fixtures/$f"
done
python3 "$here/sfu_rom.py" "$work/fixtures/c22_sfu_rom.inc" \
    "$work/fixtures/valence_g10_sfu.sv" "$work/fixtures/valence_g12_sfu_coeff.svh"
# Move the standalone harness job stubs into the actual SoC IMEM bound.
sed -e 's/stub_base = 0x10000/stub_base = 0x0e00/' \
    -e 's/rom((stub_base + warps \* stub_stride) \/ 4, ebreak)/rom(0x4000 \/ 4, ebreak)/' \
    -e 's/entry + 4 \* program.size() <= stub_base/entry + 4 * program.size() <= 0x4000/' \
    "$handoff/repro/fixtures/sim_g11.hpp" >"$work/fixtures/sim_g11.hpp"
vr=$(verilator -getenv VERILATOR_ROOT)
nice -n 15 ionice -c2 -n7 g++ -std=c++17 -O2 \
    -I"$work/fixtures" -I"$work/obj" -I"$vr/include" -I"$vr/include/vltstd" \
    "$here/replay.cpp" "$work/obj/Vgpu_zu15eg_multiwarp__ALL.a" \
    "$vr/include/verilated.cpp" "$vr/include/verilated_threads.cpp" -pthread -o "$work/bin/replay"
