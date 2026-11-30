#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd -P)
scratch=$(realpath -e "$1")
weights=$2
tokenizer=$3
prompts=$4
golden=$5
low=(nice -n 15 ionice -c2 -n7)
cd "$root"
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR="$scratch/tmp"
mkdir -p "$scratch"/{tmp,native,model,logs}
python3 runtime/p22_contract/instrument.py "$root/runtime" "$scratch/model"
"${low[@]}" make -C runtime -j2 OUT="$scratch/native" CFLAGS='-O3 -ffp-contract=off' c11b-qwen >"$scratch/logs/native.log" 2>&1
"${low[@]}" gcc -std=c99 -O3 -ffp-contract=off -Wall -Wextra -Werror -DYSYX_C11B_NATIVE \
    -Iruntime -Iruntime/p22_contract -c "$scratch/model/p22_replay_ref.c" -o "$scratch/model/ref.o"
"${low[@]}" gcc -std=c99 -O3 -Wall -Wextra -Werror \
    -c runtime/p22_contract/p22_vc.c -o "$scratch/model/p22.o"
"${low[@]}" gcc "$scratch/model/"{ref,p22}.o \
    "$scratch/native/"{c11b_qwen_chat,c11_qwen_bpe,c11b_qwen_ops,c11b_qwen_z15,z15_p22,z15_cmdq,hal_linux_uio,z15_dualhp,hal_reference_c6}.o \
    -lm -o "$scratch/model/p22"
echo 'prompt,compared,matched,passes' >"$scratch/logs/prompts.csv"
for key in p1 p2 p3 fib short; do
    min=64; max=64; dump=()
    case "$key" in
        p1) dump=(--dump-logits "$scratch/logs/p1.logits");;
        fib) max=192;;
        short) min=1; max=24;;
    esac
    log="$scratch/logs/$key"
    "${low[@]}" "$scratch/model/p22" --backend p21a-reference --target p17 --weights "$weights" \
        --tokenizer "$tokenizer" --min-new-tokens "$min" --max-new-tokens "$max" --trace-steps on \
        --prompt "$(cat "$prompts/qwen-$key.prompt")" "${dump[@]}" >"$log.txt" 2>"$log.log"
    sed -nE 's/^decode_step=[0-9]+ token=([0-9]+) .*/\1/p' "$log.log" >"$log.ids"
    grep -E '^P22_ROUTES rms=[1-9][0-9]* quant=[1-9][0-9]* swiglu=[1-9][0-9]* rope=[1-9][0-9]* pack=[1-9][0-9]* gqa=[1-9][0-9]* top=[1-9][0-9]*$' "$log.log" >>"$scratch/logs/route-coverage.log"
    cmp "$log.ids" "$golden/$key.ids"
    test "$(wc -l < "$log.ids")" -eq "$max"
    printf '%s,%s,%s,PASS\n' "$key" "$max" "$max" >>"$scratch/logs/prompts.csv"
done
printf '%s  %s\n' 71afc9bd944a42359c1f4b8de87ab7a70ecfe58f5a3097384fe210fef9d90cc7 \
    "$scratch/logs/p1.logits" | sha256sum -c >"$scratch/logs/logits-sha.log"
test "$(stat -c %s "$scratch/logs/p1.logits")" = 38895616
python3 runtime/gpu/c22/check_fib.py "$scratch/logs/fib.txt" >"$scratch/logs/fib-check.log"
