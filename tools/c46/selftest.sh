#!/bin/sh
set -eu
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS.txt
for model in 0.8B 2B; do
    for ctx in 128 512 1024 2048; do
        wire=$(printf 'Hello\n你好\n/reset\nHello\n/quit\n' | MODEL="$model" CTX="$ctx" sh ./run-chat.sh --mock)
        printf '%s\n' "$wire" | grep -q 'Hello! This is a Gen3 offline check.'
        printf '%s\n' "$wire" | grep -q '你好！这是 Gen3 离线自检。'
        test "$(printf '%s\n' "$wire" | grep -c " ctx=$ctx mode=single$")" -eq 3
    done
done
printf 'PASS C46 2 models × 4 context limits\n'
