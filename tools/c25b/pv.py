"""Block-128 PV with two signed INT8 dots and a reusable KV sum."""
import numpy as np

BIAS = 128 * 256 + 128


def split_unsigned(q):
    q = np.asarray(q, dtype=np.uint16)
    return ((q >> 8).astype(np.int16) - 128).astype(np.int8), (
        (q & 255).astype(np.int16) - 128).astype(np.int8)


def split_dot(q, v):
    hi, lo = split_unsigned(q)
    v64 = np.asarray(v, dtype=np.int64)
    return (hi.astype(np.int64) @ v64) * 256 + lo.astype(np.int64) @ v64 + BIAS * v64.sum(axis=0)


def quantized_block(gain):
    gain = np.asarray(gain, dtype=np.float32)
    if gain.ndim != 1 or not 1 <= len(gain) <= 128 or np.any(gain < 0) or not np.isfinite(gain).all():
        raise ValueError("finite nonnegative gain vector of length 1 to 128 required")
    peak = float(gain.max())
    if not peak:
        return np.zeros_like(gain, dtype=np.uint16), 0.0
    exponent = int(np.frexp(peak)[1]) - 16
    unit = np.ldexp(1.0, exponent)
    if np.rint(peak / unit) > 65535:
        unit *= 2
    return np.rint(gain.astype(np.float64) / unit).astype(np.uint16), unit
