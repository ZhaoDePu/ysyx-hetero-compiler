"""Real C23 W4 checkpoint paired PV and long-context experiment."""
import argparse
import csv
import ctypes as ct
import json
from pathlib import Path
import random
import time

import numpy as np
from tools.c23_qwen15b import phases
from tools.c23_qwen15b_eval import Integer, V, save

def metrics(x, y):
    x, y = x.astype(np.float64) / 65536, y.astype(np.float64) / 65536
    return dict(cosine=float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))),
                max_abs_logit=float(np.abs(x-y).max()), ref_top1=int(x.argmax()),
                int8_top1=int(y.argmax()))

def model(args, block, long_rope=None):
    m = Integer(args.library, args.weights)
    m.lib.q15_experiment.argtypes = [ct.c_void_p, ct.c_uint, ct.c_void_p]
    m.lib.q15_experiment.restype = ct.c_int
    if m.lib.q15_experiment(m.state, block, None if long_rope is None else long_rope.ctypes.data):
        raise ValueError("experiment configuration rejected")
    return m

def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, dict.fromkeys(k for row in rows for k in row))
        out.writeheader()
        out.writerows(rows)

def short(args, prompts):
    for block in args.blocks:
        these = args.out / str(block)
        these.mkdir(exist_ok=True)
        driver = model(args, block)
        results, rows = [], []
        for p in prompts:
            name = p["name"]
            first = these / f"{name}.first-logits"
            seq = driver.generate(p["ids"], p["minimum"], p["maximum"], first)
            previous = np.fromfile(args.baseline / first.name, "<i4")
            current = np.fromfile(first, "<i4")
            if not block and not np.array_equal(previous, current):
                raise ValueError(f"unmodified C23 logits differ: {name}")
            rows.append(dict(prompt=name, block=block, **metrics(previous, current)))
            results.append(seq)
            print(block, name, rows[-1], flush=True)
        args.out, dest = these, args.out
        try:
            save(args, [(p["name"], p["prompt"], p["minimum"], p["maximum"]) for p in prompts], results)
        finally:
            args.out = dest
            driver.lib.q15_close(driver.state)
        table(these / "pv-precision.csv", rows)

def long_context(args, prompts):
    cos, sin = phases(np.arange(8192), np.float64)
    rope = np.rint(np.stack((cos, sin), axis=-1) * 65536).astype("<i4")
    p = {p["name"]: p["ids"] for p in prompts}
    fillers = [p[x] for x in ("p1", "p2", "p3", "dry", "amphibian")]
    suffix = p["chairs"]
    rng = random.Random(24)
    context = []
    while len(context) < 8192:
        context.extend(rng.choice(fillers))
    for length in (2048, 8192):
        context[length-len(suffix):length] = suffix
    (args.out / "long-input.ids").write_text("\n".join(map(str, context[:8192])) + "\n")
    output = {}
    for block in args.blocks:
        driver = model(args, block, rope)
        output[block] = {}
        then = time.monotonic()
        for i, token in enumerate(context[:8192], 1):
            capture = i in (2048, 8192)
            driver.step(token, capture)
            if capture:
                output[block][i] = driver.score.copy()
                driver.score.tofile(args.out / f"context-{i}-block-{block}.logits")
                if block and 0 in output:
                    rows = [dict(context=n, block=b, **metrics(output[0][n], scores))
                            for b, captures in output.items() if b
                            for n, scores in captures.items()]
                    table(args.out / "long-precision.csv", rows)
            if i % 256 == 0:
                print(f"long block={block} context={i} elapsed={time.monotonic()-then:.2f}s", flush=True)
        driver.lib.q15_close(driver.state)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for x in ("library", "weights", "baseline", "tokenizer", "fib_check", "out"):
        p.add_argument("--" + x.replace("_", "-"), type=Path, required=True)
    p.add_argument("--blocks", type=int, nargs="+", required=True)
    p.add_argument("--long", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.reference = None
    prompts = json.loads((args.baseline / "prompts.json").read_text())
    (long_context if args.long else short)(args, prompts)

if __name__ == "__main__":
    main()
