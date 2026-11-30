#!/usr/bin/env bash
set -euo pipefail
handoff=$(realpath -e "$1")
work=$(realpath -e "$2")
case "$work" in
    /dev/shm/ysyx_compiler_c22|/dev/shm/ysyx_compiler_c22/*) ;;
    *) echo 'Use the dedicated C22 tmpfs directory.' >&2; exit 2;;
esac
mkdir -p "$work"/{bin,fixtures,logs,tmp}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR="$work/tmp"
export CCACHE_DISABLE=1 OBJCACHE=
frozen="$handoff/asic-handoff-g12-events-8t8w"
(cd "$frozen" && sha256sum --quiet -c SHA256SUMS.txt)
cp "$frozen/valence_sc_g12d_8t8w_te_on.sv" "$work/rtl.sv"
nice -n 15 ionice -c2 -n7 verilator --cc --build -j 2 --threads 1 \
    --top-module gpu_zu15eg_multiwarp --Mdir "$work/obj" -MAKEFLAGS OBJCACHE= \
    -GNUM_WARPS=8 -GDATA_ADDR_BITS=18 -GBANKS=4 -GNUM_CORES=2 -GLANES=4 -GSTACK_BYTES=256 \
    -Wno-fatal --output-split 5000 "$work/rtl.sv" >"$work/logs/build.log" 2>&1
