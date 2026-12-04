"""KV8 signed cache payload and exact Wave2 scale semantics."""
import numpy as np

SCALE_BYTES = 64
WIDTH = 256


def quantize_head(values):
    x = np.ascontiguousarray(values, "<f4")
    if x.shape != (WIDTH,) or not np.isfinite(x).all():
        raise ValueError("invalid KV8 head")
    step = np.maximum(np.float32(1), np.floor(np.abs(x).max()*np.float32(65536)/np.float32(127)+np.float32(.5)))
    scale = np.float32(step*np.float32(2**-16))
    ratios = x/scale
    code = np.clip(np.copysign(np.floor(np.abs(ratios)+np.float32(.5)), x), -127, 127).astype("i1")
    return code, scale, (code.astype("<f4")*scale).astype("<f4")


def encode(values):
    if len(values) != 4:
        raise ValueError("expected K0/K1/V0/V1")
    blocks = [quantize_head(x) for x in values]
    scales = np.asarray([row[1] for row in blocks], "<f4").tobytes()
    state = b"".join(row[0].tobytes() for row in blocks)+scales.ljust(SCALE_BYTES,b"\0")
    return state, np.stack([row[2] for row in blocks])
