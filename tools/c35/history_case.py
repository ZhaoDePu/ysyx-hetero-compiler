"""Generate a frozen-Tile case for live packed-cache dequantization."""
import argparse
from pathlib import Path

from tools.c33.quant_case import fixture
from tools.c34.execution import LayerGraph, RESULT
from tools.c35.history import HEADS, RECORD, microcode, unpack_head


def make(native, obj, out):
    g = LayerGraph(None)
    blob = native.read_bytes()
    code = bytearray()
    pcs = {}
    for name, entry in microcode().items():
        pcs[name] = len(code)//4
        code.extend(entry)
    ext = g.external(blob)
    decoded = [unpack_head(g, pcs, ext, blob, head) for head in range(HEADS)]
    fixture(out, g.image(obj), bytes(code), bytes(g.init), bytes(g.gold), g.counts,
            output_offset=RESULT, decoded_ddr=decoded, ctx=len(blob)//RECORD,
            historical_record_bytes=RECORD, reads_native_packed=True,
            scope="frozen RTL native signed KV8 decode with dynamic metadata scales")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("native", "obj", "out"):
        p.add_argument(arg, type=Path)
    make(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
