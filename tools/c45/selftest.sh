#!/bin/sh
set -eu
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS.txt
case "$(uname -m)" in
    x86_64) cli=./bin/gen3-chat-x86-64 ;;
    aarch64) cli=./bin/gen3-chat-aarch64 ;;
    *) echo "Unsupported host architecture" >&2; exit 2 ;;
esac
wire=$(printf 'Hello\n你好\n/reset\nHello\n/quit\n' | "$cli" --mock)
printf '%s\n' "$wire" | grep -q 'Hello! This is a Gen3 offline check.'
printf '%s\n' "$wire" | grep -q '你好！这是 Gen3 离线自检。'
test "$(printf '%s\n' "$wire" | grep -c '^gen3 perf ')" -eq 3
printf 'PASS C45 offline chat\n'
