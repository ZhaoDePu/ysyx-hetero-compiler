#!/bin/sh
set -eu
cd "$(dirname -- "$0")"
sha256sum -c SHA256SUMS.txt
case "$(uname -m)" in
 x86_64) x=./bin/valence_gen2_e2e.x86-64; isa=./bin/c37_isa.x86-64 ;;
 aarch64) x=./bin/valence_gen2_e2e; isa=./bin/c37_isa.aarch64 ;;
 *) echo "unsupported host" >&2; exit 2 ;;
esac
"$x" --check-plan --stages ./0.8B --ddr-base 0x40000000 --ddr-size 0x20000000
"$x" --check-plan --stages ./2B --ddr-base 0x800000000 --ddr-size 0x60000000
"$isa" ./0.8B/npc.bin 0x40000000 0x20000000 0x3ef
"$isa" ./2B/npc.bin 0x800000000 0x60000000 0x3ff
if "$isa" ./0.8B/npc.bin 0x40000000 0x20000000 0x1ef; then
 echo "missing microcode page capability unexpectedly accepted" >&2
 exit 1
fi
printf '%s\n' 'C37 offline kit self-test PASS'
