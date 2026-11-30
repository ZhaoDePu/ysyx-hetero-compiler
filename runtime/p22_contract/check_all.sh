#!/usr/bin/env bash
set -euo pipefail
package=$(realpath -e "$1")
checker=$2
batch=("$package/exp-q24-le.bin")
for input in "$package"/vectors/*.in.bin; do
    name=$(basename "$input" .in.bin)
    batch+=("$input" "$package/vectors/$name.out.bin")
done
"$checker" "${batch[@]}"
