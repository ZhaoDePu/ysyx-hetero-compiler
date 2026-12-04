#!/bin/bash
# Test shipping VC microcode on the signed P3-M4 sequencer.
set -euo pipefail
if [[ $# != 5 ]]; then
  echo 'usage: vc-tests.sh STAGE SIGNED_TILE_SHA256 WAVE_SO VC_BIN PRIVATE_DIRECTORY' >&2
  exit 2
fi
stage=$(realpath "$1")
manifest=$(realpath "$2")
wave=$(realpath "$3")
image=$(realpath "$4")
work=$(realpath -m "$5")
repo=$(cd -- "$(dirname -- "$0")/../.." && pwd)
mkdir -- "$work"
(cd "$stage" && sha256sum -c "$manifest") > "$work/source-sha.log"
python3 -B - "$image" >"$work/vc.hex" <<'PY'
from pathlib import Path
import struct, sys
code = Path(sys.argv[1]).read_bytes()
assert len(code) == 4096
for word in struct.unpack("<1024I", code):
    print(f"{word:08x}")
PY
cd "$repo"
python3 -B -m tools.c39.dn_fixture "$wave" "$work/vc.hex"
cd "$stage"
nice -n 15 ionice -c2 -n7 verilator --binary --timing --top-module top1_tb \
  -j 2 --threads 1 -Wno-fatal --Mdir "$work/obj" \
  rtl/a12_vc_fp_pkg.sv rtl/a12_vc_coeff_pkg.sv rtl/a12_vc_sfu.sv \
  rtl/a12_vc_store.sv rtl/a12_vc_topk.sv rtl/z15_p2b_fp.sv rtl/z15_p2b_sfu.sv \
  rtl/z15_p3_vc_exec.sv rtl/z15_p3_i2f.sv rtl/a12_vc_wave2.sv \
  "$repo/tools/c39/top1_tb.sv" >"$work/build.log" 2>&1
nice -n 15 ionice -c2 -n7 "$work/obj/Vtop1_tb" "+rom=$work/vc.hex"
