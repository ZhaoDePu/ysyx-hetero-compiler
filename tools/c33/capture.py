"""Freeze Wave2 candidate activation ranges and real Layer 0 FFN vectors."""
import argparse
import json
from pathlib import Path

import numpy as np

from tools.c32.eval import EOS, SEEDS, decode, generate
from tools.c32.model import AuditedDense, Wave2
from tools.c30.cpu import safe_fib


class RangedDense(AuditedDense):
    def __init__(self, *args):
        super().__init__(*args)
        self.inputs = {}
        self.head_input = None

    def project(self, key, x):
        if key == "model.language_model.embed_tokens.weight" and self.head_input is None:
            self.head_input = np.ascontiguousarray(x.copy(), "<f4")
        a = self.inputs.setdefault(key, {"max_abs": 0.0, "calls": 0, "outside_values": 0})
        mag = np.abs(x)
        a["max_abs"] = max(a["max_abs"], float(mag.max()))
        a["calls"] += 1
        a["outside_values"] += int(np.count_nonzero(mag > 128))
        return super().project(key, x)


class CapturedWave2(Wave2):
    def __init__(self, weights, lib):
        super().__init__(weights, lib)
        self.ffn = None

    def layer(self, s, x, state, kind, capture=None):
        old = self.ffn
        self.ffn = capture if s.endswith((".layers.0.", ".layers.3.")) else None
        if self.ffn is not None:
            self.ffn["layer_input"] = x.copy()
            gamma = self.w.auxiliary(s + "input_layernorm.weight") + 1
            self.ffn["input_gamma"] = np.ascontiguousarray(gamma, "<f4")
        try:
            y = super().layer(s, x, state, kind, capture)
            if self.ffn is not None:
                self.ffn["layer_out"] = y.copy()
            return y
        finally:
            self.ffn = old

    def norm(self, s, x):
        v = super().norm(s, x)
        if self.ffn is not None and s.endswith(".post_attention_layernorm"):
            self.ffn["post_attention"] = x.copy()
            self.ffn["post_attn_gamma"] = np.asarray(self.w.auxiliary(s + ".weight") + 1, "<f4")
            self.ffn["ffn_normalized"] = v.copy()
        return v


def run(model, c31, source, native, wave2, out, fib):
    folder = source / model
    w = RangedDense(folder, c31 / "models" / f"{model}-f1-gen21.bin", native)
    wave = CapturedWave2(w, wave2)
    captures = {}
    tokens, _, _, _ = generate(wave, SEEDS, 8, capture=captures)
    out.mkdir(exist_ok=False, parents=True)
    np.save(out / "head-input.npy", w.head_input, allow_pickle=False)
    for layer, capture in captures.items():
        np.savez_compressed(out / f"ffn-L{layer}.npz", **capture)
    facts = {"model": model, "greedy": tokens, "input_prompt_ids": list(SEEDS)}
    if fib:
        reference = c31 / "cpu" / "2B-fib" / "fib.json"
        seed = json.loads(reference.read_bytes())["frozen_prompt"]
        ids, _, _, _ = generate(wave, seed, 192, minimum=64, stop=True)
        text = decode(folder, ids)
        (out / "fib.txt").write_text(text, encoding="utf-8")
        tests = safe_fib(text)
        facts.update(fib_tests=tests, fib_matches=sum(k["actual"] == k["expected"] for k in tests),
                     fib_tokens=len(ids), eos=list(EOS))
    facts.update(ranges=w.inputs, s32_ranges=w.audit)
    (out / "input-ranges.json").write_text(json.dumps(facts, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=("0.8B", "2B"))
    for name in ("c31", "source", "native", "wave2", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--fib", action="store_true")
    a = p.parse_args()
    run(**vars(a))


if __name__ == "__main__":
    main()
