"""Build the original VC microcode plus the split-PV entry and bit gold."""
import argparse
import json
from pathlib import Path
import struct

import numpy as np
from tools.c25.tc_vectors import words
from tools.c25b.pv import split_unsigned
from tools.vc_asm import assemble, disassemble


def create(out):
    root = Path("firmware/gen2_npc")
    source = (root / "pv_split.vcs").read_text()
    out.mkdir(parents=True, exist_ok=True)
    (out / "pv_split.vcs").write_text(source)
    standalone, _ = assemble(source)
    (out / "pv_split.bin").write_bytes(standalone)
    correction = (root / "pv_correct.vcs").read_text()
    (out / "pv_correct.vcs").write_text(correction)
    repair, _ = assemble(correction)
    (out / "pv_correct.bin").write_bytes(repair)
    whole, entries = assemble((root / "vc_wave2b.vcs").read_text() + "\n" +
                              (root / "dequant_q16.vcs").read_text() + "\n" + source + "\n" + correction)
    assert assemble(disassemble(whole, entries)) == (whole, entries)
    (out / "vc_ucode_c25b.bin").write_bytes(whole)
    (out / "entries.json").write_text(json.dumps(entries, indent=2) + "\n")
    rng = np.random.default_rng(22516)
    direct = np.array([0, 0.499, 0.5, 1.5, 2.5, 127.5, 128.5, 255.5,
                       256.5, 32767.5, 32768.5, 65534.5, 65535], np.float32)
    cases = {"random-ties": (np.r_[direct, rng.uniform(0, 65535, 128-len(direct))], 0.25),
             "byte-boundaries": (np.arange(128)*512 + 255, 2.0),
             "zeros": (np.zeros(128), 0.0)}
    for name, (x, inverse) in cases.items():
        values = (x / inverse if inverse else x).astype("<f4")
        code = np.rint(values * np.float32(inverse)).astype(np.uint16)
        hi, lo = split_unsigned(code)
        d = out / name
        d.mkdir(exist_ok=True)
        (d / "microcode.hex").write_text("".join(f"{w:08x}\n" for (w,) in struct.iter_unpack("<I", standalone)))
        (d / "inverse.hex").write_text(np.float32(inverse).tobytes()[::-1].hex()+"\n")
        for filename, array in (("gains", values), ("high", hi.astype("<i4")), ("low", lo.astype("<i4"))):
            words(d / f"{filename}.hex", array.view(np.uint8).reshape(8, 64))

    # Verify the real Stage 0 arithmetic at the output of the same
    # signed activation contract, including both saturation extremes.
    q = np.array([0,65535,0,65535],dtype=np.uint16)[:,None] * np.ones((1,128),dtype=np.uint16)
    v = np.broadcast_to(np.array([-128,127,-1,1]*8,np.int8),(128,32)).astype(np.int64)
    hi,lo = split_unsigned(q)
    d = out / "correct"
    d.mkdir(exist_ok=True)
    (d / "microcode.hex").write_text("".join(f"{w:08x}\n" for (w,) in struct.iter_unpack("<I", repair)))
    for name, array in (("raw",hi.astype(np.int64)@v*256+lo.astype(np.int64)@v),
                        ("sum", np.tile(v.sum(axis=0),(4,1))), ("expected",q.astype(np.int64)@v)):
        words(d / f"{name}.hex", array.astype("<i4").view(np.uint8).reshape(8,64))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    create(p.parse_args().out)
