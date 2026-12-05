#!/bin/sh
set -eu
kit=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$kit"
sha256sum -c SHA256SUMS.txt
scratch=$(mktemp -d "${TMPDIR:-/tmp}/valence-c42-selftest.XXXXXX")
trap 'rm -f "$scratch/gen3.so"; rmdir "$scratch"' EXIT HUP INT TERM
"${CC:-cc}" -std=c99 -O2 -Wall -Wextra -Werror -fno-fast-math \
  -ffp-contract=off -fPIC -shared reference/c42/golden.c -lm -o "$scratch/gen3.so"
python3 -B reference/c42/vectors.py vectors --library "$scratch/gen3.so"
python3 -B reference/c42/check_real.py . "$scratch/gen3.so"
