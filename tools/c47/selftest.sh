#!/bin/sh
set -eu
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS.txt
for model in 0.8B 2B; do
    for m in 1 2 4; do
        wire=$(printf 'Hello\nHello\n/reset\nHello\n/quit\n' |
               MODEL="$model" CTX=2048 sh ./run-chat.sh --mock --mtp "$m" --draft ngram)
        test "$(printf '%s\n' "$wire" | grep -c '^gen3 perf ')" -eq 3
        if [ "$m" -gt 1 ]; then
            test "$(printf '%s\n' "$wire" | grep -c " mtp_m=$m mtp_draft=ngram ")" -eq 3
        fi
    done
done
printf 'PASS C47 mock M1/M2/M4 for both models\n'
