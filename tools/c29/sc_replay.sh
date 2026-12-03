#!/usr/bin/env bash
# Replay the exact TC->SC partial-sum boundary for the real C28 2B L0 activation.
set -euo pipefail
if [[ $# -lt 7 || $# -gt 8 ]]; then
    echo 'usage: sc_replay.sh LATEST G15D C26 C28 RISCV_TOOLCHAIN NEW_SCRATCH NEW_OUT [STREAM_FIXTURE]' >&2
    exit 2
fi
hw=$(realpath "$1"); gpu=$(realpath "$2"); c26=$(realpath "$3"); c28=$(realpath "$4")
riscv=$(realpath "$5")
mkdir "$6" "$7"
scratch=$(realpath "$6"); out=$(realpath "$7")
stream=
if [[ $# -eq 8 ]]; then stream=$(realpath "$8"); fi
cd "$(dirname "$0")/../.."
export TMPDIR="$scratch" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
low=(nice -n15 ionice -c2 -n7)
cc_flags=(-std=c99 -O2 -Wall -Wextra -Werror -ffp-contract=off -I runtime -I tools/c25)
(cd "$hw" && sha256sum -c SHA256SUMS.txt) >"$out/latest-sha.log"
(cd "$gpu" && sha256sum -c SHA256SUMS.txt) >"$out/g15d-sha.log"
"${low[@]}" cc "${cc_flags[@]}" -shared -fPIC tools/c29/sc_ref.c runtime/p22_contract/p22_vc.c -o "$scratch/sc_ref.so"
"${low[@]}" cc "${cc_flags[@]}" -shared -fPIC -mavx2 tools/c26/reference.c runtime/p22_contract/p22_vc.c -o "$scratch/c26_model.so"
"${low[@]}" cc "${cc_flags[@]}" tools/c29/{sc_ref,sc_test}.c runtime/p22_contract/p22_vc.c -lm -o "$scratch/sc-test"
"$scratch/sc-test" "$out/adversarial-s48.bin" "$out/adversarial.fp32" >"$out/sc-edges.log"
"${low[@]}" python3 -B -m tools.c29.sc_vectors "$c26" "$c28" "$scratch/sc_ref.so" "$scratch/c26_model.so" "$scratch" "$out" >"$out/vector.log"
for kind in reduce expand; do
    clang --target=riscv32 -march=rv32i -mabi=ilp32 -c "tools/c29/sc_$kind.S" -o "$scratch/sc-$kind.o"
    env "LD_LIBRARY_PATH=$riscv/host-lib" "$riscv/bin/riscv64-linux-gnu-ld" -m elf32lriscv -Ttext=0 "$scratch/sc-$kind.o" -o "$scratch/sc-$kind.elf"
    llvm-objcopy-18 -O binary "$scratch/sc-$kind.elf" "$out/sc-$kind.bin"
done
"${low[@]}" verilator -cc --exe --build -j 2 --top-module a12_tc_job --threads 1 --Mdir "$scratch/tc-vlt" -Wno-fatal \
    "$hw"/rtl/{zu15eg_dot_pair,a12_tc_unpack,a12_tc_pe_array,a12_tc_scale,a12_tc_core,a12_tc_wave1,a12_tc_job}.sv \
    "$(realpath tools/c29/sc_tc_replay.cpp)" >"$out/tc-verilator-build.log" 2>&1
mapfile -t files < <(sed 's/\r$//;s|^|'"$gpu"'/|' "$gpu/rtl/files.f")
"${low[@]}" verilator -cc --exe --build -j 2 --top-module a12_sc4_compat --threads 1 --Mdir "$scratch/gpu-vlt" -Wno-fatal \
    "${files[@]}" "$(realpath tools/c29/sc_gpu_replay.cpp)" >"$out/g15d-verilator-build.log" 2>&1
mapfile -t files < <(sed 's/\r$//;s|^|'"$hw"'/|' "$hw/files.f")
"${low[@]}" iverilog -g2012 -DSYNTHESIS -s tb_c28_engine -o "$scratch/tc-fourstate.vvp" \
    "${files[@]}" tools/c28/engine_replay.sv >"$out/tc-iverilog-build.log" 2>&1
for name in f1 f2 int8-g128;do
    python3 -B -m tools.c29.sc_tc_smoke "$scratch/tc-$name.raw" "$scratch/tc-$name.vec" "$out/tc-$name-single.input"
    "${low[@]}" vvp "$scratch/tc-fourstate.vvp" "+input=$scratch/tc-$name.vec" >"$out/tc-$name-iverilog.log" 2>&1
    "${low[@]}" "$scratch/tc-vlt/Va12_tc_job" "$scratch/tc-$name.raw" "$out/tc-$name-observed.bin" >"$out/tc-$name.log"
done
"${low[@]}" "$scratch/gpu-vlt/Va12_sc4_compat" "$out/sc-reduce.bin" 4 "$out/adversarial-s48.bin" "$out/adversarial.fp32" "$out/adversarial-rtl.fp32" >"$out/sc-adversarial-rtl.log"
for row in '1 32' '2 64'; do
    read -r fmt groups <<<"$row"
    cmp "$out/qkv-f$fmt-s48.bin" "$out/tc-f$fmt-observed.bin"
    "${low[@]}" "$scratch/gpu-vlt/Va12_sc4_compat" "$out/sc-reduce.bin" "$groups" "$out/tc-f$fmt-observed.bin" \
        "$out/qkv-f$fmt-golden.fp32" "$out/qkv-f$fmt-sc-rtl.fp32" >"$out/full-f$fmt.log"
    cmp "$out/qkv-f$fmt-golden.fp32" "$out/qkv-f$fmt-sc-rtl.fp32"
done
if [[ -n "$stream" ]];then
    "${low[@]}" "$scratch/gpu-vlt/Va12_sc4_compat" "$out/sc-expand.bin" expand "$stream/real-qkv-dense-b0b1.bin" \
        "$stream/real-qkv-native-b0b1.bin" "$out/sc-expand-observed.bin" >"$out/sc-expand-rtl.log"
    cmp "$out/sc-expand-observed.bin" "$stream/real-qkv-native-b0b1.bin"
fi
cat "$out"/full-f*.log
