"""Independent stdlib validator for the C25B native U16 PV golden files."""
from pathlib import Path
import struct


def verify(root):
    tc = 0
    for case in sorted((root / "tc").iterdir()):
        rows,g,fold = map(int, (case/"shape.txt").read_text().split())
        if not 1 <= rows <= 16//fold or g not in (32,64,128) or fold not in (1,2):
            raise ValueError(f"{case.name}: invalid tile")
        q = struct.unpack(f"<{rows*g}H",(case/"q.u16").read_bytes())
        v = struct.unpack(f"<{g*32}b",(case/"v.i8").read_bytes())
        gold = struct.unpack(f"<{rows*32}q",(case/"pv.i64").read_bytes())
        expected = tuple(sum(q[r*g+i]*v[i*32+c] for i in range(g)) for r in range(rows) for c in range(32))
        if expected != gold:
            raise ValueError(f"{case}: PV differs")
        tc += 1
    if tc != 24:
        raise ValueError("TC fixture set incomplete")
    vc = root/"vc"
    new = (vc/"vc_ucode_c25b.bin").read_bytes()
    suffix = (vc/"pv_split.bin").read_bytes() + (vc/"pv_correct.bin").read_bytes()
    if len(new) != 988 or len(suffix) != 108 or not new.endswith(suffix):
        raise ValueError("bad Gen2 VC image")
    print(f"C25B_KIT_PASS TC={tc} VC_bytes={len(new)}")


if __name__=="__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    verify(p.parse_args().root)
