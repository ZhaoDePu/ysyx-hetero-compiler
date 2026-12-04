"""Capture genuine 0.8B tokens and the corresponding native K0/K1/V0/V1 records."""
import argparse
import json
from pathlib import Path

import numpy as np

from tools.c26.reference import State
from tools.c32.eval import SEEDS
from tools.c33.capture import RangedDense
from tools.c34.capture import LayerCapture
from tools.c34.kv import encode
from tools.c35.history import decode


def run(source, weights, native, wave2, prior, out):
    # Use the frozen C33 real greedy trajectory after the same two prompt tokens.
    track = json.loads(prior.read_bytes())["greedy"]
    ids = list(SEEDS) + track[:6]
    model = LayerCapture(RangedDense(source, weights, native), wave2)
    state = State()
    out.mkdir(exist_ok=False)
    packed = b""
    for pos, token in enumerate(ids):
        trace = {}
        model.step(token, state, capture=trace)
        rec = trace[3]
        v = rec["weight:model.language_model.layers.3.self_attn.v_proj"].reshape(2,256)
        entry, decoded = encode(np.concatenate((rec["rope_k"], v), axis=0))
        if not np.array_equal(decoded, np.concatenate((rec["key"], rec["value"]))):
            raise ValueError(f"capture and native KV8 domain disagree at {pos}")
        if pos and not np.array_equal(decode(packed), rec["prior_kv"].reshape(pos,4,256)):
            raise ValueError(f"native history does not match chronological reference at {pos}")
        if pos in (1,7):
            np.savez_compressed(out/f"layer3-pos{pos}.npz", **rec)
            (out/f"history-ctx{pos+1}.bin").write_bytes(packed+entry)
        packed += entry
    (out/"tokens.json").write_text(json.dumps(ids)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "weights", "native", "wave2", "prior", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
