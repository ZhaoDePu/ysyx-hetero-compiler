"""Offline Q/K reciprocal scaling for the 128-element KV8 records."""

import argparse
import json
import mmap
from pathlib import Path
import shutil

import numpy as np

from tools.c11_qwen_export import sha256
from tools.c23_qwen15b import HEADS, KV_HEADS, LAYERS


def gain_for(key, query):
    # Bound each Q-side rotated pair by 512 in calibrated prompts, leaving
    # a factor of two for the signed Q16 output clamp. Only shrink K outliers.
    target = np.maximum(0.125, 2 * np.median(key, axis=1, keepdims=True))
    need = np.ceil(np.log2(np.maximum(key / target, 1)))
    safe = np.floor(np.log2(512 / np.maximum(query, 1e-6)))
    return np.left_shift(1, np.clip(np.minimum(need, safe), 0, 6).astype(np.int64))


def rescale(data, t, gain, expand):
    rows, cols = t["shape"]
    if len(gain) != rows:
        raise ValueError("gain must be shared across each RoPE pair")
    scale = np.ndarray((cols // 64, rows), "<u4", data, offset=t["scale_offset"])
    bias = np.ndarray((rows,), "<i4", data, offset=t["extent_end"])
    old_scale = scale.astype(np.int64)
    old_bias = bias.astype(np.int64)
    if expand:
        s = old_scale * gain
        b = old_bias * gain
    else:
        s = np.maximum(1, (old_scale + gain // 2) // gain)
        b = np.sign(old_bias) * ((np.abs(old_bias) + gain // 2) // gain)
    if (s > 0xffffffff).any() or (b < -0x80000000).any() or (b > 0x7fffffff).any():
        raise ValueError("Q/K equalization overflows a stored scale or bias")
    scale[:] = s
    bias[:] = b


def export(source, statistics, output):
    meta = json.loads(source.with_suffix(".json").read_text())
    if source.stat().st_size != meta["bytes"] or sha256(source) != meta["sha256"]:
        raise ValueError("invalid source image")
    tmp = output.with_suffix(".part")
    shutil.copyfile(source, tmp)
    layers = []
    with np.load(statistics) as stats, tmp.open("r+b") as f, mmap.mmap(f.fileno(), 0) as data:
        for idx in range(LAYERS):
            key = stats[f"rope/k/{idx}"]
            query = stats[f"rope/q/{idx}"]
            gain = gain_for(key, query)
            k = np.concatenate((gain, gain), axis=1)
            q = np.repeat(k, HEADS // KV_HEADS, axis=0)
            for role, factors, expand in (("q", q, True), ("k", k, False)):
                rescale(data, meta["tensors"][f"{idx}.self_attn.{role}_proj"], factors.ravel(), expand)
            layers.append(dict(layer=idx, changed=int((gain > 1).sum()), max_gain=int(gain.max()),
                               key_peak_before=float(key.max()), key_peak_after=float((key / gain).max()),
                               query_peak_after=float((query * gain).max())))
    tmp.replace(output)
    meta.update(sha256=sha256(output), kq_equalization_layers=layers,
                kq_stats_sha256=sha256(statistics), base_image=source.name)
    output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "statistics", "output"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    export(args.source, args.statistics, args.output)


if __name__ == "__main__":
    main()
