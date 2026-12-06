"""Normalize C47's multi-slot templates to the P5 signed G3MC header."""
import argparse
from pathlib import Path
import struct


def repack(root):
    for model in ("0.8B", "2B"):
        for mode in ("single", "dual"):
            for slots in (2, 3, 4):
                path = root / model / f"{mode}-m{slots}.g3mc.bin"
                raw = path.read_bytes()
                magic, version = struct.unpack_from("<II", raw)
                if magic != 0x434D3347 or version not in (0x00030001, 0x00030002):
                    raise ValueError(f"unexpected G3MC header in {path}")
                if version == 0x00030001:
                    path.write_bytes(raw[:4] + struct.pack("<I", 0x00030002) + raw[8:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    repack(parser.parse_args().kit)
