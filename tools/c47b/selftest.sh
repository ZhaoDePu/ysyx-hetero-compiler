#!/bin/sh
set -eu
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS.txt
prompt='Hello
Hello
/reset
Hello
/quit'
for model in 0.8B 2B; do
    for ctx in 128 512 1024 2048; do
        for chunk in 1 2 4; do
            out=$(printf '%s\n' "$prompt" | MODEL="$model" CTX="$ctx" sh ./run-chat.sh \
                --mock --mtp "$chunk" --draft ngram --prefill-chunk "$chunk")
            test "$(printf '%s\n' "$out" | grep -c "^gen3 perf .*ctx=$ctx mode=")" -eq 3
            if [ "$chunk" -gt 1 ]; then
                test "$(printf '%s\n' "$out" | grep -c "^gen3 perf .*mtp_m=$chunk .*prefill_chunk=$chunk$")" -eq 3
            fi
        done
    done
done
printf 'PASS C47B mock: 2 models, 4 context limits, 3 prefill/decode widths\n'
