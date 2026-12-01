"""Replay the identical frozen and held-out prompts through both 1.5B math paths."""

import argparse
import csv
import ctypes as ct
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from tools.c14_qwen_quality import decode
from tools.c23_quality import FROZEN, HOLDOUT, repeated_tokens
from tools.c23_qwen15b import Official, V, ids_for, validate

STOPS = (151643, 151645)


def cases(args):
    return [(key, (args.prompts / f"qwen-{key}.prompt").read_text(encoding="utf-8").rstrip("\n"), lo, hi)
            for key, lo, hi in FROZEN] + [(key, q, 1, 48) for key, q in HOLDOUT.items()]


def generation(float_model, jobs, ids, out):
    x, states = float_model.prefill(ids)
    scores = float_model.head(x)
    results = [[] for _ in jobs]
    rows = list(range(len(jobs)))
    while rows:
        nxt, positions, remaining = [], [], []
        for j, row in enumerate(rows):
            key, _, lo, hi = jobs[row]
            if not results[row]:
                scores[j].astype("<f4").tofile(out / f"{key}.first-logits")
            token = pick(scores[j], len(results[row]) < lo)
            results[row].append(token)
            if token not in STOPS and len(results[row]) < hi:
                nxt.append(token)
                positions.append(len(ids[row]) + len(results[row]) - 1)
                remaining.append(row)
            else:
                print(f"{key} completed {len(results[row])}", flush=True)
        rows = remaining
        if rows:
            scores = float_model.head(float_model.step(nxt, positions, rows, states))
    return results


def pick(score, mask):
    best = int(score.argmax())
    if mask and best in STOPS:
        value = score[list(STOPS)].copy()
        score[list(STOPS)] = -np.inf if score.dtype.kind == "f" else np.iinfo(score.dtype).min
        best = int(score.argmax())
        score[list(STOPS)] = value
    return best


class Integer:
    def __init__(self, library, model):
        self.lib = ct.CDLL(str(library))
        self.lib.q15_open.argtypes = [ct.c_char_p]
        self.lib.q15_open.restype = ct.c_void_p
        for name in ("q15_close", "q15_reset"):
            method = getattr(self.lib, name)
            method.argtypes = [ct.c_void_p]
            method.restype = None
        self.lib.q15_step.argtypes = [ct.c_void_p, ct.c_uint, ct.c_void_p]
        self.lib.q15_step.restype = ct.c_int
        self.state = self.lib.q15_open(bytes(model))
        if not self.state:
            raise ValueError(f"cannot parse {model}")
        self.score = np.empty(V, dtype="<i4")

    def step(self, token, finish):
        ptr = self.score.ctypes.data if finish else None
        if self.lib.q15_step(self.state, token, ptr):
            raise ValueError(f"integer reference rejected token {token}")

    def generate(self, tokens, lo, hi, first):
        self.lib.q15_reset(self.state)
        for token in tokens[:-1]:
            self.step(token, False)
        current = tokens[-1]
        result = []
        for j in range(hi):
            self.step(current, True)
            if j == 0:
                self.score.tofile(first)
            current = pick(self.score, j < lo)
            result.append(current)
            if current in STOPS:
                break
        return result


def compare(first, gold):
    a = np.fromfile(first, "<i4").astype(np.float64)
    b = np.fromfile(gold, "<f4").astype(np.float64)
    if len(a) != V or len(b) != V:
        raise ValueError("first-step logits must cover the whole vocabulary")
    a5 = np.argsort(-a, kind="stable")[:5]
    b5 = np.argsort(-b, kind="stable")[:5]
    return {"cosine": float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))),
            "top1": int(a5[0] == b5[0]), "top5_overlap": len(set(a5) & set(b5))}


def save(args, jobs, seqs):
    bpe = args.tokenizer.read_bytes()
    rows = []
    for (key, _, _, _), ids in zip(jobs, seqs):
        text = decode(bpe, ids)
        target = args.out / f"{key}.txt"
        target.write_text(text, encoding="utf-8")
        (args.out / f"{key}.ids").write_text("".join(f"{i}\n" for i in ids))
        row = {"prompt": key, "generated": len(ids), "repeat4": repeated_tokens(ids),
               "utf8_replacements": text.count("\ufffd")}
        if key == "fib":
            proc = subprocess.run([sys.executable, "-I", "-B", str(args.fib_check), str(target)],
                                  capture_output=True, text=True, timeout=5)
            (args.out / f"{key}.numeric").write_text(proc.stdout + proc.stderr, encoding="utf-8")
            row["fib_numeric"] = 6 if proc.returncode == 0 else 0
        if args.reference:
            row.update(compare(args.out / f"{key}.first-logits", args.reference / f"{key}.first-logits"))
            baseline = [int(t) for t in (args.reference / f"{key}.ids").read_text().split()]
            row["same_index_fp32"] = sum(a == b for a, b in zip(baseline, ids))
        rows.append(row)
        print(json.dumps(row), flush=True)
    with (args.out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, dict.fromkeys(k for row in rows for k in row))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cli", "tokenizer", "prompts", "fib-check", "out"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--library", type=Path)
    kind = p.add_mutually_exclusive_group(required=True)
    kind.add_argument("--official", type=Path)
    kind.add_argument("--integer", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = cases(args)
    ids = [ids_for(args.cli, args.tokenizer, prompt) for _, prompt, _, _ in jobs]
    (args.out / "prompts.json").write_text(json.dumps(
        [dict(name=j[0], prompt=j[1], minimum=j[2], maximum=j[3], ids=seq)
         for j, seq in zip(jobs, ids)], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.official:
        seqs = generation(Official(validate(args.official)), jobs, ids, args.out)
    else:
        integer = Integer(args.library, args.integer)
        try:
            seqs = []
            for (key, _, lo, hi), tokens in zip(jobs, ids):
                seqs.append(integer.generate(tokens, lo, hi, args.out / f"{key}.first-logits"))
                print(f"{key} completed {len(seqs[-1])}", flush=True)
        finally:
            integer.lib.q15_close(integer.state)
    save(args, jobs, seqs)


if __name__ == "__main__":
    main()
