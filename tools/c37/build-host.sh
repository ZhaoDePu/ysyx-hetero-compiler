#!/bin/sh
set -eu
if [ "$#" -ne 2 ]; then
    echo 'usage: build-host.sh COMPILER OUTPUT_DIRECTORY' >&2
    exit 2
fi
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
cc=$1
destination=$2
mkdir -p "$destination"
destination=$(cd -- "$destination" && pwd)
cd "$root"
nice -n 15 ionice -c2 -n7 "$cc" -O2 -std=c99 -Wall -Wextra -Werror \
    -ffunction-sections -fdata-sections -Wl,--gc-sections \
    -Itools/c25 -Itools/c29 -Iruntime tools/c37/board.c tools/c36/address.c \
    tools/c36/runner.c tools/c36/iomem.c tools/c30/loader_core.c \
    tools/c29/ps_relay.c tools/c30/native_ref.c -o "$destination/valence_gen2_e2e"
nice -n 15 ionice -c2 -n7 "$cc" -O2 -std=c99 -Wall -Wextra -Werror \
    tools/c37/isa.c -o "$destination/c37_isa"
