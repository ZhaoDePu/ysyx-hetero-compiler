#!/bin/sh
set -eu
kit=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
cd "$kit"
sha256sum -c SHA256SUMS.txt
machine=$(uname -m)
case "$machine" in
    x86_64) host=./bin/valence_gen2_e2e.x86-64 ;;
    aarch64) host=./bin/valence_gen2_e2e ;;
    *) printf 'unsupported host: %s\n' "$machine" >&2; exit 2 ;;
esac
"$host" --check-window --ddr-base 0x40000000 --ddr-size 0x20000000 \
    --iomem-snapshot ./step18-iomem.snapshot.txt
if "$host" --check-window --ddr-base 0x800000000 --ddr-size 0x60000000 \
    --iomem-snapshot ./step18-iomem.snapshot.txt; then
    printf 'System RAM unexpectedly accepted\n' >&2
    exit 1
fi
if "$host" --check-window --ddr-base 0x40000000 --ddr-size 0x20001000; then
    printf 'oversized low DDR window unexpectedly accepted\n' >&2
    exit 1
fi
if [ "$#" -gt 0 ]; then
    printf '%s  %s\n' 'f1db7394fda4da6b0e35a4f49ded84e1cfbf39a9d3384d6f7659d6bac329c887' "$(realpath "$1")" | sha256sum -c -
fi
printf 'C36 offline kit self-test PASS\n'
