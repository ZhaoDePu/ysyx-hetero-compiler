"""Two Wave 1 group descriptors, exact E8M0 ×256, and U16 signed-bias gold."""
import argparse
from pathlib import Path

import numpy as np
from tools.c25.tc_vectors import words
from tools.gen2_pack import native_panels
from tools.c25b.pv import BIAS, split_unsigned


def fixture(path, q, values, fold):
    path.mkdir(parents=True, exist_ok=True)
    m, g = q.shape
    hi, lo = split_unsigned(q)
    n = g // (4 * fold)
    panel = np.zeros((2 * n, 64), np.int8)
    for band, digits in enumerate((hi, lo)):
        panel[band*n:(band+1)*n, :m*4*fold] = digits.reshape(m, n, 4*fold).transpose(1, 0, 2).reshape(n, -1)
    words(path / "a.hex", panel.view(np.uint8))
    for tc in (0, 1):
        native = native_panels(values[:, tc*16:(tc+1)*16].T.view(np.uint8), 0, g, fold, m)
        b = np.zeros((n, 128), np.uint8)
        b[:, :fold*64] = native.reshape(n, -1)
        words(path / f"b{tc}.hex", b)
    v = values.astype(np.int64)
    scaled = hi.astype(np.int64) @ v * 256 + lo.astype(np.int64) @ v
    correction = BIAS * v.sum(axis=0)
    expected = q.astype(np.int64) @ v
    assert np.array_equal(expected, scaled + correction)
    for name, data in (("raw", scaled), ("corrected", expected), ("sum", v.sum(axis=0))):
        words(path / f"{name}.hex", data.astype("<i8").view(np.uint8).reshape(-1, 32*8))
    (path / "shape.txt").write_text(f"{m} {g} {fold}\n")
    q.astype("<u2").tofile(path / "q.u16")
    values.tofile(path / "v.i8")
    expected.astype("<i8").tofile(path / "pv.i64")


def create(root):
    rng = np.random.default_rng(2516)
    for m in (1, 4, 8):
        for f in (1, 2):
            for g in (32, 64, 128):
                q = rng.integers(0, 65536, (m, g), dtype=np.uint16)
                q[0, :8] = [0, 1, 127, 255, 256, 32768, 65534, 65535]
                v = rng.integers(-128, 128, (g, 32), dtype=np.int8)
                v[:, :3] = [-128, 127, 0]
                fixture(root / f"m{m}-g{g}-f{f}", q, v, f)
    q = rng.integers(0, 65536, (6, 128), dtype=np.uint16)
    v = rng.integers(-128, 128, (128, 32), dtype=np.int8)
    fixture(root / "m6-g128-f2", q, v, 2)
    q = np.broadcast_to(np.array([[0], [65535], [0], [65535]], np.uint16), (4, 128))
    v = np.broadcast_to(np.array([-128, 127] * 16, np.int8), (128, 32))
    fixture(root / "bounds", q, v, 2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    create(p.parse_args().out)
