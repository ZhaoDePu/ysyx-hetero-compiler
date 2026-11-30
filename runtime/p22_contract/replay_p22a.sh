#!/usr/bin/env bash
set -euo pipefail
# Use the ABI-frozen Phase 22A model as read-only input. C++ outputs are private.
root=$(cd "$(dirname "$0")/../.." && pwd -P)
scratch=$(realpath -e "$1")
hardware=$2
model=$3
sdk=$4
vectors=$(realpath -e "$5")
shift 5
revision=$(printenv P22_RTL_REVISION || echo a6f067be40d55310ee73814f263d1191c39b6e5a)
features=()
case "$revision" in
    a6f067be40d55310ee73814f263d1191c39b6e5a) ;;
    d57fb70f7dc55278e4fa96ee11a779371f3e3e15) features=(-DC22_RTL_P22B);;
    *) echo 'Unsupported RTL revision.' >&2; exit 2;;
esac
low=(nice -n 15 ionice -c2 -n7)
mkdir -p "$scratch"/{source,tmp,bin}
export TMPDIR="$scratch/tmp" OMP_NUM_THREADS=1 LC_ALL=C
git -C "$hardware" archive "$revision" \
    fpga/z15_phase21a/sim/phase21a_board.cpp fpga/z15_phase19a/sim/phase19a_board.cpp \
    fpga/z15_phase18_cmdq/sim/cmdq_board.cpp fpga/z15_step2_v2/sim/closed_loop.cpp \
    fpga/z15_step2_v2/app/z15_golden.h fpga/z15_step2_v2/app/z15_mmio.h \
    fpga/z15_phase22/rom | tar -x -C "$scratch/source"
cd "$root"
for src in z15_cmdq z15_p22; do
    "${low[@]}" cc -std=c99 -O2 -Wall -Wextra -Werror -c "runtime/$src.c" -o "$scratch/bin/$src.o"
done
closed="$scratch/source/fpga/z15_step2_v2"
if test -n "$(printenv P22_RTL_REVISION || true)" && [[ "$revision" == d57fb70* ]]; then
    git -C "$hardware" show "$revision:fpga/z15_phase22/sim/add-hp3-model.py" >"$scratch/add-hp3-model.py"
    python3 "$scratch/add-hp3-model.py" "$closed/sim/closed_loop.cpp" "$closed/sim/p22b.cpp"
    mv "$closed/sim/p22b.cpp" "$closed/sim/closed_loop.cpp"
fi
"${low[@]}" c++ "${features[@]}" -std=c++17 -O2 -DZ15_DEEP_AXI -Iruntime -I"$scratch/source" -I"$model" \
    -I"$closed/sim" -I"$closed/app" -I"$sdk/include" -I"$sdk/include/vltstd" \
    runtime/tests/c22_p22a_rtl.cpp "$scratch/bin/z15_cmdq.o" "$scratch/bin/z15_p22.o" \
    "$model/Vz15_bd_axi_shell__ALL.a" "$model/"{verilated,verilated_dpi,verilated_threads}.o \
    -pthread -o "$scratch/bin/replay"
cd "$scratch/source"
if [[ $# == 1 && ( $1 == link || $1 == tri ) ]]; then
    "${low[@]}" "$scratch/bin/replay" "$1"
elif [[ $# == 2 && $1 == q8 ]]; then
    "${low[@]}" "$scratch/bin/replay" q8 "$vectors/$2.in.bin" "$vectors/$2.out.bin"
elif [[ $# == 3 && $1 == top ]]; then
    "${low[@]}" "$scratch/bin/replay" top "$vectors/$2.in.bin" "$vectors/$2.out.bin" "$3"
else
    if [[ $# == 2 && ( $1 == gqa || $1 == gqa-resident ) ]]; then
        "${low[@]}" "$scratch/bin/replay" "$1" "$vectors/$2.in.bin" "$vectors/$2.out.bin"
        exit
    fi
    if [[ $# == 2 && $1 == rope && ( $2 == 0 || $2 == 1 ) ]]; then
        "${low[@]}" "$scratch/bin/replay" rope "$vectors/rope-real-seq32.in.bin" "$vectors/rope-real-seq32.out.bin" \
            "$vectors/kv8-real-seq32.in.bin" "$vectors/kv8-real-seq32.out.bin" "$2"
        exit
    fi
    echo 'Use link, q8 CASE, top CASE (1|4|8), tri, rope (0|1), or gqa[-resident] CASE.' >&2
    exit 2
fi
