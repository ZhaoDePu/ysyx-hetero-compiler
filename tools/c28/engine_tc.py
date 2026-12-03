"""Make P2B TC jobs from C25 wire fixtures and the C26 real QKV golden."""
import argparse
import hashlib
import json
import struct
import subprocess
from pathlib import Path

from tools.c25.tc_vectors import create

FORMATS = ("int8", "w4zp", "mxfp4", "mxfp6", "b158")
QKV = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
CONFIG, ACT, WEIGHT0, WEIGHT1, OUT = 0x0C6000, 0x0C0000, 0x080000, 0x100000, 0x0C8000


def lanes(path, width):
    rows = [bytes.fromhex(line)[::-1] for line in path.read_text().splitlines()]
    if not rows or any(len(row) != width for row in rows):
        raise ValueError(f"invalid {width}B lines in {path}")
    return rows


def lines(addr, image):
    if addr % 64 or len(image) % 64:
        raise ValueError("unaligned TC image")
    return [[addr + off, image[off:off + 64].hex()] for off in range(0, len(image), 64)]


def case(src, name, step, oracle, output, tensor=QKV):
    fields = (src / "metadata.txt").read_text().split()
    wire, fold, m, g, exponent, zero = (int(v, 16 if i == 5 else 10) for i, v in enumerate(fields[:6]))
    real = len(fields) == 8
    w_mode, ref_exp = tuple(map(int, fields[6:])) if real else (2, 14)
    a_mode = 0 if real else 2
    scale = lanes(src / "scale.hex", 64)[0] if real else struct.pack("<32H", *([exponent] * 32))
    config = struct.pack("<QQ", zero, zero).ljust(64, b"\0") + scale
    config += struct.pack("<16H", *([0x3C00 if real else 127] * 16)).ljust(64, b"\0")
    a = b"".join(lanes(src / "a.hex", 64))
    b0, b1 = (b"".join(row[:64 * fold] for row in lanes(src / f"b{i}.hex", 128)) for i in range(2))
    legacy = b"".join(row[i:i + 6] for row in lanes(src / "expected.hex", 256)
                      for i in range(0, 256, 8))
    folder = output / name
    folder.mkdir()
    wire_path = folder / "tc-wire-input.bin"
    expected_path = folder / "tc-golden.bin"
    wire_path.write_bytes(struct.pack("<7I", wire, fold, m, g, w_mode, a_mode, ref_exp & 255) + config + a + b0 + b1)
    subprocess.run([str(oracle), str(wire_path), str(expected_path)], check=True)
    expected = expected_path.read_bytes()
    if expected != legacy:
        raise ValueError(f"{name}: C oracle differs from C25/C26 recorded golden")
    desc = (CONFIG | (ACT << 22) | (WEIGHT0 << 44) | (WEIGHT1 << 66) | (OUT << 88)
            | (m << 110) | ((fold == 2) << 115) | ((g.bit_length() - 6) << 116)
            | ((wire | wire << 3) << 118) | ((w_mode | w_mode << 2) << 124)
            | (a_mode << 128) | ((ref_exp & 255) << 130))
    regions = ((CONFIG, config), (ACT, a), (WEIGHT0, b0), (WEIGHT1, b1))
    reads = [dict(space="sram", start=addr, size=len(data), write=False) for addr, data in regions]
    writes = [dict(space="sram", start=OUT, size=len(expected), write=True)]
    provenance = dict(kind=("C26 actual Qwen3.5-2B W4+zp L0 QKV weight shard" if tensor == QKV else
                            "C26 actual Qwen3.5-2B W4+zp weight shard") if real
                      else "C25 deterministic synthetic wire fixture",
                      golden="independent C99 signed 48-bit output",
                      wire_format=wire, f=fold, m=m, g=g, reference_exp=ref_exp,
                      real_activation=False, sha256=hashlib.sha256(expected).hexdigest())
    if real:
        provenance.update(json.loads((src / "format.json").read_text()))
        provenance["weight_tensor"] = tensor
    return dict(name=name, step=step, sram_init=[line for addr, data in regions for line in lines(addr, data)],
                sram_expected=lines(OUT, expected), ucode=[], provenance=provenance,
                jobs=[dict(name="dual_tc", queue=3, descriptor=hex(desc), accesses=reads + writes, after=[])])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("c26_case", "scratch", "out", "oracle"):
        p.add_argument(arg, type=Path)
    p.add_argument("--representative", action="store_true", help="only emit the C26 FA/MTP shards")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.representative:
        specs = [
            ("model.language_model.layers.3.self_attn.q_proj.weight", "real-q35-tc-fa-q"),
            ("mtp.fc.weight", "real-q35-tc-mtp-fc"),
        ]
        cases = [case(a.c26_case / tensor, name, 6, a.oracle, a.out, tensor) for tensor, name in specs]
        (a.out / "tc-representative.json").write_text(json.dumps(cases, indent=2) + "\n")
        return
    create(a.scratch)
    cases = [case(a.scratch / f"fmt{fmt}-f2", f"tc-{name}", 3, a.oracle, a.out)
             for fmt, name in enumerate(FORMATS)]
    cases.append(case(a.c26_case / QKV, "real-q35-tc-qkv", 5, a.oracle, a.out))
    (a.out / "tc.json").write_text(json.dumps(cases, indent=2) + "\n")


if __name__ == "__main__":
    main()
