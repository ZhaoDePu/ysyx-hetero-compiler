#!/usr/bin/env python3
"""Reconcile C19 board readbacks with model-derived P21A byte counts."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import re


def record(path):
    line = next(s for s in path.read_text(encoding="utf-8").splitlines() if s.startswith("decode_step=2 "))
    return {name: int(value) for name, value in re.findall(r"(\w+)=([0-9]+)(?=\s|$)", line)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shapes", type=Path)
    parser.add_argument("board_log", type=Path)
    parser.add_argument("p21a_log", type=Path)
    parser.add_argument("debug_log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    types = {"q": "qkv", "k": "qkv", "v": "qkv", "o": "o_proj", "gate": "gate_up",
             "up": "gate_up", "down": "down_proj", "head": "lm_head"}
    totals = defaultdict(lambda: [0, 0, 0])
    seen = set()
    with (args.output / "d2h-by-tensor.csv").open("w", newline="", encoding="utf-8") as out:
        w = csv.writer(out)
        w.writerow(("layer", "tensor", "k", "n", "weight_bits", "mode", "planes",
                    "c19_host_bytes", "p21a_host_bytes", "extra_debug_host_bytes"))
        for s in args.shapes.read_text().splitlines():
            if not s.startswith("P21A_SHAPE "):
                continue
            layer, kind, k, n, bits, block16, planes = s.split()[1].split(",")
            layer, k, n, bits, block16, planes = map(int, (layer, k, n, bits, block16, planes))
            assert (layer, kind) not in seen and k % 64 == 0
            seen.add((layer, kind))
            before = (k // 64) * n * planes * 4
            after = 32 if kind == "head" else n * 4
            debug = n * 4 if kind == "head" else 0
            w.writerow((layer, kind, k, n, bits, "block16" if block16 else "group_scale", planes, before, after, debug))
            for i, size in enumerate((before, after, debug)):
                totals[types[kind]][i] += size
    assert seen == {(layer, kind) for layer in range(24) for kind in types if kind != "head"} | {(24, "head")}
    board = record(args.board_log)
    assert board["read_other_bytes"] == 0
    before, after, debug = [sum(columns) for columns in zip(*totals.values())]
    assert board["host_read_bytes"] == before == 42857472
    for kind, sizes in totals.items():
        assert board[f"read_{kind}_bytes"] == sizes[0]
    for path, expected_debug in ((args.p21a_log, 0), (args.debug_log, debug)):
        samples = [s for s in path.read_text().splitlines() if s.startswith("decode_step=")]
        assert len(samples) > 1
        for s in samples[:-1]:
            counts = {name: int(value) for name, value in re.findall(r"(p21a_\w+)=(\d+)", s)}
            assert counts == dict(p21a_partial_bytes=before, p21a_d2h_bytes=after,
                                  p21a_debug_d2h_bytes=expected_debug), (path, s)
    assert after < 1500000
    with (args.output / "d2h-summary.csv").open("w", newline="", encoding="utf-8") as out:
        w = csv.writer(out)
        w.writerow(("tensor_group", "c19_board_bytes", "p21a_modeled_bytes", "extra_debug_bytes"))
        w.writerows((kind, *sizes) for kind, sizes in totals.items())
        w.writerow(("total", before, after, debug))
    print(f"P21A_D2H_PASS tensor_count={len(seen)} before={before} after={after} diagnostic={after+debug}"
          f" reduction_pct={(1-after/before)*100:.6f}")


if __name__ == "__main__":
    main()
