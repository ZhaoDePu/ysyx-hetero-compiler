"""Emit the P6A repair plan from the unchanged C49 nine-macro image."""
from pathlib import Path
from struct import unpack_from
import argparse


def kv_only(source):
    prefix = (0x434D3347, 0x30002, 9)
    if len(source) < 352 or unpack_from("<3I", source) != prefix:
        raise ValueError("Expected the v3.2 nine-macro companion repair plan")
    expect = [(3, 5), (1, 0), (3, 1), (1, 0), (1, 0), (1, 0),
              (3, 4), (4, 0), (6, 0)]
    if [tuple(source[64+i*32:66+i*32]) for i in range(9)] != expect:
        raise ValueError("Unexpected companion stage order")
    if unpack_from("<3I", source, 28) != (0, 1, 1):
        raise ValueError("Expected one active lane")
    if unpack_from("<I", source, 296)[0] != 8 or source[295] >> 4 != 1 or source[327] >> 4 != 1:
        raise ValueError("Expected N=8 and a committing GQA and BARRIER")
    result = bytearray(source)
    result[289] = 1
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.write_bytes(kv_only(a.source.read_bytes()))
