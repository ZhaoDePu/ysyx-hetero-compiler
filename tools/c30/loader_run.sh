#!/bin/sh
set -eu
loader_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PYTHONPATH="$loader_dir/python${PYTHONPATH:+:$PYTHONPATH}" \
    exec python3 -B -m tools.c30.loader_ladder "$loader_dir/ladder" "$@"
