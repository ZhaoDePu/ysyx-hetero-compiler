#!/bin/bash
# Re-create the signed P3-M4 input in a new private directory.
set -euo pipefail
if [[ $# != 4 ]]; then
  echo 'usage: stage.sh FPGA_REPO A14_HANDOFF SIGNED_TILE_SHA256 PRIVATE_DIRECTORY' >&2
  exit 2
fi
fpga=$(realpath "$1")
handoff=$(realpath "$2")
manifest=$(realpath "$3")
work=$(realpath -m "$4")
commit=801601e0c73bb43a68e8fa36e8a6ccbc122824eb
mkdir -- "$work"
git -C "$fpga" archive "$commit" fpga/z15_gen2 | tar -xf - -C "$work"
python3 -I -B "$work/fpga/z15_gen2/p3/stage.py" "$handoff" "$work/stage"
(cd "$work/stage" && sha256sum -c "$manifest")
mkdir -p -- "$work"/extras/{adapt,rtl}
for file in adapt/a12_gen2_fpga_banks.sv adapt/z15_gen2_mul_mreg.sv \
            rtl/z15_gen2_fw_ram.sv rtl/z15_gen2_sram_2mib_uram.sv; do
  cp -- "$work/fpga/z15_gen2/$file" "$work/extras/$file"
done
(cd "$work/extras" && sha256sum adapt/*.sv rtl/*.sv)
