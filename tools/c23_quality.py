"""Run the P22 integer reference against the frozen prompts and Chinese holdouts."""

import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from tools.c11_qwen_export import VOCAB

FROZEN = (("p1", 64, 64), ("p2", 64, 64), ("p3", 64, 64), ("fib", 64, 192), ("short", 1, 24))
HOLDOUT = {
    "amphibian": "青蛙是两栖动物吗？请用一句中文说明理由。",
    "dry": "三条毛巾摊开同时晾晒，三小时都干了。六条毛巾在相同条件下同时晾晒，需要几小时？请解释。",
    "chairs": "教室有三排椅子，每排四把。搬走两把后还剩几把？只回答数字。",
}
STEP = re.compile(r"^decode_step=[0-9]+ token=([0-9]+) ", re.M)


def repeated_tokens(tokens):
    size = len(tokens)
    return max(
        (period for period in range(1, min(24, size // 4) + 1)
         if any(tokens[k:k+4*period] == tokens[k:k+period]*4 for k in range(size - 4*period + 1))),
        default=0)


def evaluate(args, key, prompt, min_tokens, max_tokens, scores):
    directory = args.out / args.name
    stem = directory / key
    transcript, logs, logits = (stem.with_suffix(x) for x in (".txt", ".log", ".logits.part"))
    cmd = [str(args.cli), "--backend", "p21a-reference", "--target", "p17",
           "--weights", str(args.image), "--tokenizer", str(args.tokenizer),
           "--trace-steps", "on", "--min-new-tokens", str(min_tokens),
           "--max-new-tokens", str(max_tokens), "--prompt", prompt]
    if scores:
        cmd += ["--dump-logits", str(logits)]
    with transcript.open("w", encoding="utf-8") as out, logs.open("w", encoding="utf-8") as err:
        subprocess.run(cmd, stdout=out, stderr=err, check=True)
    raw = transcript.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    if raw != text.encode("utf-8"):
        stem.with_suffix(".utf8.raw").write_bytes(raw)
        transcript.write_text(text, encoding="utf-8")
    log = logs.read_text(encoding="utf-8")
    if not re.search(r"^P22_ROUTES rms=[1-9]\d* quant=[1-9]\d* swiglu=[1-9]\d* "
                     r"rope=[1-9]\d* pack=[1-9]\d* gqa=[1-9]\d* top=[1-9]\d*$", log, re.M):
        raise ValueError("Some operators bypassed the integer P22 reference")
    ids = list(map(int, STEP.findall(log)))
    stem.with_suffix(".ids").write_text("".join(f"{x}\n" for x in ids))
    row = dict(variant=args.name, prompt=key, tokens=len(ids), max_tokens=max_tokens,
               repeated_period_4x=repeated_tokens(ids), replacements=text.count("\ufffd"))
    if key == "fib":
        with stem.with_suffix(".fib.log").open("w", encoding="utf-8") as f:
            proc = subprocess.run([sys.executable, "-I", "-B", args.fib, transcript], stdout=f,
                                  stderr=subprocess.STDOUT, timeout=5)
        match = re.search(r"(?m)^([0-6])/6\b", stem.with_suffix(".fib.log").read_text())
        row["fib_correct"] = int(match.group(1)) if match else 0
        if proc.returncode == 0 and row["fib_correct"] != 6:
            raise ValueError("Inconsistent Fibonacci evaluator result")
    if scores:
        first = np.fromfile(logits, dtype="<i4", count=VOCAB)
        if first.size != VOCAB:
            raise ValueError("Missing first-token logits")
        logits.unlink()
        ref = args.compare / key if args.compare else None
        first.tofile(stem.with_suffix(".first-q16"))
        if ref is None:
            gold = first
        else:
            gold = np.fromfile(ref.with_suffix(".first-q16"), dtype="<i4")
        a, b = first.astype(np.float64), gold.astype(np.float64)
        order = np.arange(VOCAB)
        at, bt = np.lexsort((order, -a))[:5], np.lexsort((order, -b))[:5]
        row.update(cosine=float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))),
                   top1=int(at[0] == bt[0]), top5=len(set(at) & set(bt)),
                   first_token=int(at[0]), baseline_token=int(bt[0]))
    if args.golden:
        ids_ref = list(map(int, (args.golden / f"{key}.ids").read_text().split()))
        row["frozen_same_index"] = sum(x == y for x, y in zip(ids_ref, ids))
    print(json.dumps(row), flush=True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    for key in ("cli", "image", "tokenizer", "prompts", "fib", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--compare", type=Path)
    p.add_argument("--golden", type=Path)
    args = p.parse_args()
    (args.out / args.name).mkdir(parents=True, exist_ok=True)
    rows = [evaluate(args, name, (args.prompts / f"qwen-{name}.prompt").read_text().rstrip("\n"),
                     lo, hi, False) for name, lo, hi in FROZEN]
    args.golden = None
    rows.extend(evaluate(args, name, prompt, 1, 48, True) for name, prompt in HOLDOUT.items())
    fields = dict.fromkeys(k for r in rows for k in r)
    with (args.out / args.name / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fields)
        out.writeheader()
        out.writerows(rows)


if __name__ == "__main__":
    main()
