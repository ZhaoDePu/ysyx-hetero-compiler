"""Native M=1 comparison for the same target, temperature and EOS policy."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from tools.c24.attention import model, table
from tools.c24.speculate import pick, probability
from tools.c23_qwen15b_eval import V

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("library", "weights", "prompts", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    inputs = {row["name"]: row["ids"] for row in json.loads(args.prompts.read_text())}
    target = model(args, 0)
    rows = []
    for name in ("p1", "fib", "p2"):
        for mode in ("greedy", "sample"):
            target.lib.q15_reset(target.state)
            start = perf_counter()
            for token in inputs[name][:-1]:
                target.step(token, False)
            current = inputs[name][-1]
            ttft = 0
            ids, durations = [], []
            rng = np.random.default_rng(240624)
            for i in range(24):
                begin = perf_counter()
                target.step(current, True)
                current = pick(target.score, V) if mode == "greedy" else int(rng.choice(V, p=probability(target.score, V)))
                durations.append(perf_counter() - begin)
                if not i:
                    ttft = perf_counter() - start
                ids.append(current)
            elapsed = perf_counter() - start
            rows.append(dict(prompt=name, sampling=mode, delivered=len(ids), tau=1.0, cold_ttft_s=ttft,
                             p95_decode_step_s=float(np.quantile(durations, .95)), decode_s=sum(durations),
                             end_to_end_s=elapsed))
            (args.out / f"{name}-{mode}.ids").write_text("\n".join(map(str, ids)) + "\n")
    target.lib.q15_close(target.state)
    table(args.out / "native.csv", rows)

if __name__ == "__main__":
    main()
