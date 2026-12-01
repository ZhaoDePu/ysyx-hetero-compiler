"""Streaming official Qwen2.5-1.5B FP32 baseline and G64 single-plane exporter."""

import argparse
import json
import mmap
from pathlib import Path
import struct
import subprocess

import numpy as np

from tools.c11_qwen_export import Tensors, fp32, sha256
from tools.c23_quantize import SinglePlaneWriter, smooth_scale

REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
MODEL_BYTES = 3087467144
MODEL_SHA256 = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"
TOKENIZER_SHA256 = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
LAYERS, H, I, HEADS, KV_HEADS, D, V, CTX, LUT = 28, 1536, 8960, 12, 2, 128, 151936, 2048, 4097
G = 64
K = KV_HEADS * D
PROJECTS = tuple((f"self_attn.{p}_proj", rows, H, bias) for p, rows, bias in
                 (("q", H, True), ("k", K, True), ("v", K, True), ("o", H, False))) + (
    ("mlp.gate_proj", I, H, False), ("mlp.up_proj", I, H, False), ("mlp.down_proj", H, I, False),
)
QKV = tuple(item[0] for item in PROJECTS[:3])
GATE, UP, DOWN = (item[0] for item in PROJECTS[4:])
MODEL_CONFIG = {
    "model_type": "qwen2", "num_hidden_layers": LAYERS, "hidden_size": H, "intermediate_size": I,
    "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS, "vocab_size": V,
    "hidden_act": "silu", "use_sliding_window": False, "tie_word_embeddings": True,
    "rope_theta": 1000000.0, "rms_norm_eps": 1e-6,
}
CALIBRATION = (
    "Explain how a library can keep track of reservations, late returns, and repairs.",
    "A gardener has twelve bags of soil. Describe how she can compare two planting plans.",
    "Write pseudocode for finding the earliest free room in a calendar of overlapping meetings.",
    "Compare the causes of sea breezes and land breezes for a middle-school science class.",
    "Draft a short email about delays in a shipment, with a clear request for a new date.",
    "Show a Python function that returns the median of an unsorted list, and justify its edge cases.",
    "用中文解释温度、热量和比热容的关系，举一个日常生活的例子。",
    "请给刚到一个新城市的学生写一份周末步行计划，说明交通、时间和预算。",
    "阅读一段记账记录后应如何区分余额、收入和支出？给出一步一步的做法。",
    "简述地球自转和公转对昼夜与季节的影响，并区分两者。",
    "解释为何链表查找和哈希表查找的时间复杂度通常不同。",
    "一个程序需要维护银行流水。请用中英文并列列出三条适合做自动化测试的规则。",
)


def ids_for(cli, tokenizer, text):
    cmd = [str(cli), "--tokenizer", str(tokenizer), "--encode-chat", text]
    return [int(x) for x in subprocess.check_output(cmd, text=True).split()]


def validate(root):
    config = json.loads((root / "config.json").read_text())
    for key, value in MODEL_CONFIG.items():
        if config.get(key) != value:
            raise ValueError(f"unexpected official {key}: {config.get(key)}")
    if config.get("head_dim", H // HEADS) != D:
        raise ValueError("unexpected attention head dimension")
    model = root / "model.safetensors"
    if model.stat().st_size != MODEL_BYTES or sha256(model) != MODEL_SHA256:
        raise ValueError("official checkpoint SHA-256 or size failed")
    if sha256(root / "tokenizer.json") != TOKENIZER_SHA256:
        raise ValueError("official tokenizer SHA-256 failed")
    return model


def phases(pos, dtype):
    frequencies = 1000000 ** (-np.arange(0, D, 2, dtype=dtype) / D)
    angle = np.asarray(pos, dtype=dtype)[:, None] * frequencies
    return np.cos(angle), np.sin(angle)


class Official:
    def __init__(self, path):
        with path.open("rb") as stream:
            self.image = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        self.tensors = Tensors(self.image)
        self.embedding = self.tensors.bf16("model.embed_tokens.weight", (V, H))

    def weights(self, name, shape):
        return fp32(self.tensors.bf16("model." + name, shape))

    def layers(self, x, pos, attention, stats=None):
        cos, sin = (v[:, None, :] for v in phases(pos, np.float32))

        def rope(x):
            a, b = np.split(x, 2, axis=-1)
            return np.concatenate((a * cos - b * sin, a * sin + b * cos), axis=-1)

        for idx in range(LAYERS):
            prefix = f"layers.{idx}."

            def linear(src, project):
                name, rows, cols, bias = project
                if stats is not None:
                    stats[f"p/{idx}.{name}"] = np.max(np.abs(src), axis=0)
                    stats[f"m/{idx}.{name}"] = np.mean(np.square(src), axis=0)
                y = src @ self.weights(prefix + name + ".weight", (rows, cols)).T
                if bias:
                    y += self.weights(prefix + name + ".bias", (rows,))
                return y

            norm = self.norm(x, prefix + "input_layernorm")
            q, k, v = (linear(norm, p).reshape(len(x), h, D) for p, h in
                       zip(PROJECTS[:3], (HEADS, KV_HEADS, KV_HEADS), strict=True))
            if stats is not None:
                def pair_peak(data):
                    a, b = np.split(data, 2, axis=-1)
                    return np.sqrt(np.square(a) + np.square(b)).max(axis=0)

                stats[f"rope/k/{idx}"] = pair_peak(k)
                stats[f"rope/q/{idx}"] = pair_peak(q).reshape(KV_HEADS, HEADS // KV_HEADS, D // 2).max(axis=1)
            mix = attention(idx, rope(q), rope(k), v)
            x += linear(mix, PROJECTS[3])
            norm = self.norm(x, prefix + "post_attention_layernorm")
            gate, up = (linear(norm, p) for p in PROJECTS[4:6])
            gate /= 1 + np.exp(-np.clip(gate, -80, 80))
            gate *= up
            x += linear(gate, PROJECTS[6])
        return self.norm(x, "norm")

    def norm(self, x, name):
        root = np.sqrt(np.mean(np.square(x), axis=-1, keepdims=True) + np.float32(1e-6))
        return (x / root) * self.weights(name + ".weight", (H,))

    def prefill(self, lists, stats=None):
        lengths = [len(ids) for ids in lists]
        tokens = np.concatenate(lists)
        owner = np.repeat(np.arange(len(lists)), lengths)
        pos = np.concatenate([np.arange(n) for n in lengths])
        masked = (owner[:, None] != owner) | (pos[:, None] < pos)
        states = []

        def attention(idx, q, k, v):
            states.append([(k[owner == j], v[owner == j]) for j in range(len(lists))] if stats is None else None)
            k = np.repeat(k, HEADS // KV_HEADS, axis=1).transpose(1, 2, 0)
            v = np.repeat(v, HEADS // KV_HEADS, axis=1).transpose(1, 0, 2)
            score = (q.transpose(1, 0, 2) @ k) / np.sqrt(np.float32(D))
            score[:, masked] = -np.inf
            score -= score.max(axis=-1, keepdims=True)
            np.exp(score, out=score)
            score /= score.sum(axis=-1, keepdims=True)
            return (score @ v).transpose(1, 0, 2).reshape(len(tokens), H)

        x = self.layers(fp32(self.embedding[tokens]), pos, attention, stats)
        if stats is not None:
            stats["m/head"] = np.mean(np.square(x), axis=0)
        return x[np.cumsum(lengths) - 1], states

    def step(self, tokens, pos, rows, states):
        def attention(idx, q, k, v):
            result = np.empty((len(rows), H), dtype=np.float32)
            for j, row in enumerate(rows):
                old_k, old_v = states[idx][row]
                kn = np.concatenate((old_k, k[j:j + 1]))
                vn = np.concatenate((old_v, v[j:j + 1]))
                states[idx][row] = (kn, vn)
                score = (q[j].reshape(KV_HEADS, -1, D) @ kn.transpose(1, 2, 0)) / np.sqrt(np.float32(D))
                score -= score.max(axis=-1, keepdims=True)
                np.exp(score, out=score)
                score /= score.sum(axis=-1, keepdims=True)
                result[j] = (score @ vn.transpose(1, 0, 2)).reshape(H)
            return result

        return self.layers(fp32(self.embedding[tokens]), pos, attention)

    def head(self, x):
        result = np.empty((len(x), V), dtype=np.float32)
        for i in range(0, V, 4096):
            result[:, i:i + 4096] = x @ fp32(self.embedding[i:i + 4096]).T
        return result


def calibration(model, cli, tokenizer, out):
    ids = [ids_for(cli, tokenizer, text) for text in CALIBRATION]
    stats = {}
    model.prefill(ids, stats)
    np.savez(out, **stats)
    return {"prompts": len(ids), "tokens": sum(map(len, ids)), "sha256": sha256(out)}


def export(official, stats, out, head_bits, alpha, body=None):
    partial = out.with_suffix(".part")
    with partial.open("wb") as stream:
        stream.write(struct.pack("<8s14I", b"YSQ15B\0\0", 1, G, LAYERS, H, I, HEADS, KV_HEADS, D,
                                 V, CTX, head_bits, 24, LUT, 4295))
        writer = SinglePlaneWriter(stream, G)
        # Convert just a bounded row block of the tied matrix. The body uses
        # FP32 for a single layer at a time.
        writer.matrix("embedding/lm_head", Bf16Rows(official.embedding), head_bits, stats["m/head"])
        if body is None:
            write_body(official, writer, stats, alpha)
        else:
            meta = json.loads(body.with_suffix(".json").read_text())
            if meta["alpha"] != alpha or meta["calibration_sha256"] != str(stats["digest"]):
                raise ValueError("reused body must come from the same calibration")
            end = meta["tensors"]["embedding/lm_head"]["extent_end"]
            delta = stream.tell() - end
            with body.open("rb") as previous:
                previous.seek(end)
                for chunk in iter(lambda: previous.read(4 << 20), b""):
                    stream.write(chunk)
            for name, record in meta["tensors"].items():
                if name == "embedding/lm_head":
                    continue
                writer.parts[name] = {**record, **{k: record[k] + delta for k in
                                                 ("offset", "scale_offset", "extent_end")}}
    partial.replace(out)
    return dict(revision=REVISION, sha256=sha256(out), bytes=out.stat().st_size, alpha=alpha,
                head_bits=head_bits, kv_bits=8, group=G, calibration_sha256=str(stats["digest"]),
                parameter_bytes=sum(x["parameter_bytes"] for x in writer.parts.values()),
                tensors=writer.parts)


class Bf16Rows:
    def __init__(self, value):
        self.value = value
        self.shape = value.shape

    def __getitem__(self, key):
        return fp32(self.value[key])


def write_body(model, writer, stats, alpha):
    for idx in range(LAYERS):
        prefix = f"layers.{idx}."
        matrices = {name: model.weights(prefix + name + ".weight", (rows, cols))
                    for name, rows, cols, _ in PROJECTS}

        def shift(names):
            peak = np.maximum.reduce([np.max(np.abs(matrices[n]), axis=0) for n in names])
            if alpha == 0:
                return np.ones_like(peak)
            return smooth_scale(stats[f"p/{idx}.{names[0]}"], peak, alpha)

        attn = shift(QKV)
        middle = shift((GATE, UP))
        down = shift((DOWN,))
        writer.q16(model.weights(prefix + "input_layernorm.weight", (H,)) / attn)
        writer.q16(model.weights(prefix + "post_attention_layernorm.weight", (H,)) / middle)
        scales = {**dict.fromkeys(QKV, attn), GATE: middle, UP: middle, DOWN: down}
        for name, rows, _, bias in PROJECTS:
            scale = scales.get(name, 1)
            weight = matrices.pop(name)
            weight *= scale
            if name == UP:
                weight /= down[:, None]
            weight_diagonal = stats[f"m/{idx}.{name}"] / np.square(scale)
            writer.matrix(f"{idx}.{name}", weight, 4, weight_diagonal)
            if bias:
                writer.q16(model.weights(prefix + name + ".bias", (rows,)))
        print(f"layer {idx + 1}/{LAYERS}", flush=True)
    writer.q16(model.weights("norm.weight", (H,)))
    cos, sin = phases(np.arange(CTX), np.float64)
    writer.q16(np.stack((cos, sin), axis=-1))
    writer.align()
    writer.file.write(np.rint(np.exp(-np.arange(LUT) / 256) * (1 << 24)).astype("<u4").tobytes())
    writer.align()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("official", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--calibration", type=Path)
    ap.add_argument("--cli", type=Path)
    ap.add_argument("--tokenizer", type=Path)
    ap.add_argument("--head-bits", type=int, choices=(4, 8), default=4)
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--reuse-body", type=Path)
    args = ap.parse_args()
    model = Official(validate(args.official))
    if not args.calibration:
        print(json.dumps(calibration(model, args.cli, args.tokenizer, args.out)))
    else:
        with np.load(args.calibration) as data:
            stats = dict(data)
        stats["digest"] = sha256(args.calibration)
        ledger = export(model, stats, args.out, args.head_bits, args.alpha, args.reuse_body)
        args.out.with_suffix(".json").write_text(json.dumps(ledger, indent=2) + "\n")


if __name__ == "__main__":
    main()
