"""Replay three real tied LM-head slices near vocabulary boundaries."""
import argparse
import ctypes as ct
from pathlib import Path

import numpy as np

from tools.c31.layer_table import HEADER, MATRIX
from tools.c32.cast import program as cast
from tools.c33.ffn_graph import Graph, LIVE, RESULT
from tools.c33.quant import program
from tools.c33.quant_case import fixture


def make(table, weights, head_input, proj_lib, obj, out):
    blob = table.read_bytes()
    header = HEADER.unpack_from(blob)
    magic, version, layers, _, mat, aux, _, h, _, vocab, _, nmat, _, head, *_ = header
    if (magic, version, layers, h, vocab) != (b"C31L", 1, 25, 1024, 248320):
        raise ValueError("expected the 0.8B tied vocabulary head")
    if not (0 <= head < nmat and mat+nmat*MATRIX.size == aux <= len(blob)):
        raise ValueError("invalid C31L vocabulary table")
    offset, count, n, k, g, fmt = MATRIX.unpack_from(blob, mat+head*MATRIX.size)
    block = k//g*1152
    if (n, k, g, fmt) != (vocab, h, 64, 2) or count != n//32*block or offset%4096:
        raise ValueError("mismatched Gen2.1 tied vocabulary geometry")
    inp = np.ascontiguousarray(np.load(head_input, allow_pickle=False), "<f4")
    if inp.shape != (h,):
        raise ValueError("wrong hidden-vector dimension")
    host = ct.CDLL(str(proj_lib))
    raw = host.c32_native_w4_raw
    raw.argtypes = [ct.c_void_p, ct.c_uint, ct.c_uint, ct.c_uint, ct.c_void_p, ct.c_void_p]
    raw.restype = None
    graph = Graph(raw)
    quant = program()
    cast_fast, _ = cast("fast")
    src = graph.external(inp.tobytes())
    graph.tma(0, src, LIVE, inp.nbytes)
    graph.sync(1)
    packed = graph.quant(inp, LIVE, 0)
    starts = (0, 65472, vocab-128)
    with weights.open("rb") as image:
        for start in starts:
            row = (offset+start//32*block, 4*block, 128, k, g, fmt)
            graph.project(f"vocab-{start}-{start+127}", image, row, inp, packed, len(quant)//4)
    fixture(out, graph.image(obj), quant+cast_fast, bytes(graph.init), bytes(graph.gold), graph.counts,
            output_offset=RESULT, mailbox=bytes(graph.mail), projection_stages=graph.stages,
            projection_bytes=3*128*4, vocab_ids_tested=384, vocab_count=vocab,
            scope="three C31L tied LM-head slices")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("table", "weights", "head_input", "proj_lib", "obj", "out"):
        p.add_argument(k, type=Path)
    make(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
