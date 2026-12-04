"""Create immutable layer inputs and Wave2-C99 results for actual prompt tokens."""
import argparse
from pathlib import Path

import numpy as np

from tools.c26.reference import State
from tools.c33.capture import CapturedWave2, RangedDense
from tools.c32.eval import SEEDS


class LayerCapture(CapturedWave2):
    def __init__(self, weights, lib, *, capture_layers=(0,3)):
        super().__init__(weights, lib)
        self.trace = None
        self.current_layer = -1
        self.capture_layers = capture_layers

    def layer(self, s, x, state, kind, capture=None):
        self.trace = capture
        self.current_layer = int(s.split(".")[-2])
        if capture is not None and kind == "full_attention":
            cache = state.kv.get(s+"self_attn.", ())
            capture["prior_kv"] = np.asarray(cache, "<f4")
            capture["position"] = np.asarray(state.pos)
        try:
            return super().layer(s, x, state, kind, capture)
        finally:
            self.trace = None

    def norm(self, s, x):
        v = super().norm(s, x)
        if self.trace is not None and s.endswith((".q_norm", ".k_norm")):
            label = s.rsplit(".", 1)[1][0]
            self.trace[label+"_normal"] = v.copy()
            self.trace[label+"_gamma"] = np.ascontiguousarray(self.w.auxiliary(s+".weight")+1, "<f4")
        if self.trace is not None and s.endswith(".post_attention_layernorm"):
            self.trace["post_attention"] = x.copy()
            self.trace["post_attn_gamma"] = np.ascontiguousarray(self.w.auxiliary(s+".weight")+1, "<f4")
            self.trace["ffn_normalized"] = v.copy()
        return v

    def rope(self, x, pos):
        v = super().rope(x, pos)
        if self.trace is not None:
            self.trace["rope_q" if len(v)==self.h else "rope_k"] = v.copy()
            theta = (self.inv * pos).astype(np.float64)
            theta = np.where(np.abs(theta)>np.pi,(theta+np.pi)%(2*np.pi)-np.pi,theta)
            self.trace["theta"] = np.ascontiguousarray(theta, "<f4")
        return v

    def lin(self, key, x):
        y = super().lin(key, x)
        if self.trace is not None:
            self.trace["weight:"+key] = y.copy()
            if key.endswith((".out_proj", ".o_proj")):
                self.trace["o_input"] = x.copy()
        return y

    def step(self, token, state, *, capture=None):
        x = self.w.embed(token)
        for i, kind in enumerate(self.c["layer_types"]):
            target = capture.setdefault(i,{}) if capture is not None and i in self.capture_layers else None
            if target is not None:
                path = f"model.language_model.layers.{i}.input_layernorm.weight"
                target["input_gamma"] = np.ascontiguousarray(self.w.auxiliary(path)+1, "<f4")
                target["layer_input"] = x.copy()
                if kind == "linear_attention":
                    base = f"model.language_model.layers.{i}.linear_attn."
                    target["gate_bias"] = np.ascontiguousarray(self.w.auxiliary(base+"dt_bias"),"<f4")
                    target["neg_a"] = np.ascontiguousarray(-np.exp(self.w.auxiliary(base+"A_log")),"<f4")
                    target["dn_gamma"] = np.ascontiguousarray(self.w.auxiliary(base+"norm.weight"),"<f4")
            x = self.layer(f"model.language_model.layers.{i}.", x, state, kind, target)
            if target is not None:
                target["layer_out"] = x.copy()
        state.pos += 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "weights", "native", "wave2", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    model = LayerCapture(RangedDense(a.source,a.weights,a.native),a.wave2)
    state = State()
    a.out.mkdir(exist_ok=False, parents=True)
    for pos, token in enumerate(SEEDS):
        records = {}
        model.step(token,state,capture=records)
        for layer, data in records.items():
            np.savez_compressed(a.out/f"layer{layer}-pos{pos}.npz", **data)


if __name__ == "__main__":
    main()
