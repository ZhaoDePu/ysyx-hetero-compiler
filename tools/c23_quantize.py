"""Export calibrated single-plane Qwen2.5 candidates using archived moments."""

import argparse
import contextlib
import json
import mmap
from pathlib import Path
import struct

import numpy as np

from tools.c11_qwen_export import (
    CONFIG, EXP_POINTS, HEAD_DIM, HEADS, HIDDEN, INTER, KV_HEADS, LAYERS,
    MODEL_BYTES, MODEL_SHA256, PROJECTS, REVISION, Tensors, VOCAB, fp32, sha256,
)
from tools.c12_smoothquant import Exporter, SCALE, group_quantize, pack4, smooth_scale

MAGIC = b"YSQC23\0\0"
GROUP = 64
CONTEXT = 2048
PROFILES = {
    "W4-Full": frozenset(),
    "W4-Body-W8-Head": frozenset({"head"}),
    "W4-FFN-Mix": frozenset({"attention", "head"}),
    "W4-GateUp-W8-Rest": frozenset({"attention", "down", "head"}),
}
CLIP = (1.0, 0.975, 0.94, 0.90, 0.85, 0.79, 0.72)


def calibrated_w4(weight, importance):
    """Minimize diagonal activation-weighted error on the actual Q24 scale grid."""
    rows, width = weight.shape
    w = weight.reshape(rows, width // GROUP, GROUP)
    diag = importance.reshape(width // GROUP, GROUP)
    # Signed INT4 has a larger negative endpoint. Both endpoints inform the
    # initial scale rather than forcing a symmetric [-7,7] reconstruction.
    peak = np.maximum(w.max(axis=-1) / 7, -w.min(axis=-1) / 8)
    loss_best = np.full(w.shape[:-1], np.inf, dtype=np.float32)
    codes_best = np.empty(w.shape, dtype=np.int8)
    scales_best = np.empty(w.shape[:-1], dtype="<u4")

    def examine(scales):
        scales = np.maximum(1, np.rint(scales)).astype("<u4")
        steps = scales.astype(np.float32)[..., None] / SCALE
        codes = np.rint(w / steps).clip(-8, 7)
        loss = np.sum(np.square(w - codes * steps) * diag, axis=-1)
        improve = loss < loss_best
        loss_best[improve] = loss[improve]
        codes_best[improve] = codes[improve].astype(np.int8)
        scales_best[improve] = scales[improve]
        return codes

    for clip in CLIP:
        codes = examine(peak * (clip * SCALE))
        numerator = np.sum((w * diag) * codes, axis=-1)
        denominator = np.sum(np.square(codes) * diag, axis=-1)
        fitted = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
        examine(fitted * SCALE)
    return codes_best, scales_best


class SinglePlaneWriter(Exporter):
    def matrix(self, name, weight, bits, importance):
        rows, cols = weight.shape
        first = self.align()
        groups = cols // self.group
        stride = self.group * bits // 8
        scales_at = (first + rows * cols * bits // 8 + 63) & ~63
        for row in range(0, rows, 1024):
            span = weight[row:row + 1024]
            if bits == 4:
                codes, scales = calibrated_w4(span, importance)
                codes = pack4(codes)
            else:
                codes, scales = group_quantize(span, self.group, 8)
            for group in range(groups):
                self.file.seek(first + (group * rows + row) * stride)
                self.file.write(codes[:, group].tobytes())
                self.file.seek(scales_at + (group * rows + row) * 4)
                self.file.write(scales[:, group].tobytes())
        self.file.seek(scales_at + groups * rows * 4)
        self.parts[name] = dict(shape=[rows, cols], bits=bits, planes=1,
                                offset=first, scale_offset=scales_at, extent_end=self.file.tell(),
                                parameter_bytes=rows * cols * bits // 8 + groups * rows * 4)


def export(tensors, records, output, protect, alpha):
    get = lambda name, shape: fp32(tensors.bf16("model." + name, shape))
    policy = 8 | sum(bit for name, bit in (("attention", 1), ("down", 2), ("head", 4))
                     if name in protect)
    part = output.with_suffix(".part")
    with part.open("wb") as stream:
        stream.write(struct.pack("<8s14I", MAGIC, 1, GROUP, LAYERS, HIDDEN, INTER, HEADS, KV_HEADS,
                                 HEAD_DIM, VOCAB, CONTEXT, policy, 24, EXP_POINTS,
                                 round(CONFIG["rms_norm_eps"] * (1 << 32))))
        writer = SinglePlaneWriter(stream, GROUP)
        writer.matrix("embedding/lm_head", get("embed_tokens.weight", (VOCAB, HIDDEN)),
                      8 if "head" in protect else 4, records["m/head"])
        for layer in range(LAYERS):
            prefix = f"layers.{layer}."
            matrices = {name: get(prefix + name + ".weight",
                                  (rows, cols)) for name, rows, cols, _ in PROJECTS}
            qkv = tuple(f"self_attn.{key}_proj" for key in ("q", "k", "v"))
            ffn = ("mlp.gate_proj", "mlp.up_proj")
            down = "mlp.down_proj"

            def shift(names):
                magnitude = np.maximum.reduce([np.abs(matrices[n]).max(axis=0) for n in names])
                if not alpha:
                    return np.ones_like(magnitude)
                return smooth_scale(records[f"p/{layer}.{names[0]}"], magnitude, alpha)

            sqkv = np.ones(HIDDEN, np.float32) if "attention" in protect else shift(qkv)
            sffn = shift(ffn)
            sdown = np.ones(INTER, np.float32) if "down" in protect else shift((down,))
            writer.q16(get(prefix + "input_layernorm.weight", (HIDDEN,)) / sqkv)
            writer.q16(get(prefix + "post_attention_layernorm.weight", (HIDDEN,)) / sffn)
            factors = {**dict.fromkeys(qkv, sqkv), **dict.fromkeys(ffn, sffn), down: sdown}
            for name, rows, _, bias in PROJECTS:
                scale = factors.get(name, 1)
                weight = matrices.pop(name) * scale
                if name == ffn[1]:
                    # The compensating Down scale migrates through the linear Up leg.
                    weight /= sdown[:, None]
                projection = "attention" if name.startswith("self_attn.") else "down" if name == down else "gate_up"
                bits = 8 if projection in protect else 4
                importance = records[f"m/{layer}.{name}"] / (scale * scale)
                writer.matrix(f"{layer}.{name}", weight, bits, importance)
                if bias:
                    writer.q16(get(prefix + name + ".bias", (rows,)))
            print(f"{output.stem}: layer {layer + 1}/{LAYERS}", flush=True)
        writer.q16(get("norm.weight", (HIDDEN,)))
        phase = np.arange(CONTEXT, dtype=np.float64)[:, None] / (
            CONFIG["rope_theta"] ** (np.arange(0, HEAD_DIM, 2) / HEAD_DIM))
        writer.q16(np.stack((np.cos(phase), np.sin(phase)), axis=-1))
        writer.align()
        stream.write(np.rint(np.exp(-np.arange(EXP_POINTS) / 256) * SCALE).astype("<u4").tobytes())
        stream.write(bytes(-stream.tell() % 64))
    part.replace(output)
    return dict(name=output.stem, revision=REVISION, original_sha256=MODEL_SHA256,
                alpha=alpha, group=GROUP, kv_bits=8, bytes=output.stat().st_size,
                sha256=sha256(output),
                parameter_bytes=sum(t["parameter_bytes"] for t in writer.parts.values()),
                tensors=writer.parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("official", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    args = parser.parse_args()
    if not 0 <= args.alpha <= 1:
        parser.error("alpha must be in [0,1]")
    if args.official.stat().st_size != MODEL_BYTES or sha256(args.official) != MODEL_SHA256:
        raise ValueError("Official Qwen LFS object failed the pinned SHA-256 check")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.official.open("rb") as f, contextlib.closing(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)) as data:
        with np.load(args.calibration) as records:
            result = export(Tensors(data), records, args.out, PROFILES[args.profile], args.alpha)
    result.update(profile=args.profile, calibration_sha256=sha256(args.calibration))
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
