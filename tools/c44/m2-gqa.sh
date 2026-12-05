#!/usr/bin/env bash
set -euo pipefail
if (( $# != 6 )); then
    echo "usage: $0 P4_M2_TREE VECTOR_PACK WAVE2_RTL GOLDEN_SO SCRATCH LOG_DIR" >&2
    exit 2
fi
p4=$(realpath "$1")/fpga
fixtures=$(realpath "$2")
wave=$(realpath "$3")
gold=$(realpath "$4")
scratch=$(realpath "$5")
logs=$(realpath "$6")
vpu=$p4/z15_gen3/vpu
mkdir -p "$scratch/gqa-component"
cd "$scratch/gqa-component"
export TMPDIR="$scratch" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
src=("$wave"/a12_vc_{fp_pkg,coeff_pkg}.sv "$p4"/z15_gen2/p2b/rtl/z15_p2b_{fp,sfu}.sv
     "$p4"/z15_gen3/dne/z15_gen3_dne_fp.sv "$p4"/z15_gen3/flex/epilogue/z15_gen3_flex_quant64.sv
     "$vpu"/z15_gen3_vpu_{norm,conv_ab,gqa,rope,ratio,kv8,quant_stream,gqa_layer,result_fifo}.sv
     "$vpu"/tb_gqa_layer.sv)
prio=(nice -n 15 ionice -c3)
"${prio[@]}" iverilog -g2012 -s tb_gqa_layer -o layer.vvp "${src[@]}" > "$logs/m2-gqa-build-i.log" 2>&1
OBJCACHE= "${prio[@]}" "${VERILATOR:-verilator}" --binary --timing -j 2 --output-split 1000     -Wno-fatal -MAKEFLAGS VM_PARALLEL_BUILDS=1 --top-module tb_gqa_layer "${src[@]}" > "$logs/m2-gqa-build-v.log" 2>&1
for m in 0.8B 2B; do
    mkdir -p "$m"
    (
        cd "$m"
        "${prio[@]}" python3 -B "$vpu"/make_gqa_layer_vectors.py "$fixtures/$m/layer-vectors" "$gold" . > "$logs/m2-gqa-generate-$m.log"
        "${prio[@]}" vvp ../layer.vvp > "$logs/m2-gqa-$m.icarus.log"
        "${prio[@]}" ../obj_dir/Vtb_gqa_layer > "$logs/m2-gqa-$m.verilator.log"
    )
done
