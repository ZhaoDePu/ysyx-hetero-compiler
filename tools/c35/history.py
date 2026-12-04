"""Read Qwen3.5 native KV8 cache records using frozen TMA and VC v1.0."""
from dataclasses import dataclass
import struct

import numpy as np

from firmware.gen2_npc.build import tma
from tools.c33.quant_case import DDR
from tools.vc_asm import assemble
from tools.c35.records import APERTURE

LINE = 64
RECORD = 1088
SRAM = 0x10000
DIM = 256
HEADS = 4


def decode(blob):
    """Scalar-wire oracle for chronological K0/K1/V0/V1 token records."""
    if not blob or len(blob) % RECORD:
        raise ValueError("incomplete native KV8 record")
    result = []
    for start in range(0, len(blob), RECORD):
        codes = np.frombuffer(blob, "i1", HEADS * DIM, start).reshape(HEADS, DIM)
        scale = np.frombuffer(blob, "<f4", HEADS, start + HEADS * DIM)
        if not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("invalid native KV8 scale")
        result.append(codes.astype("<f4") * scale[:, None])
    return np.stack(result)


@dataclass(frozen=True)
class Layout:
    ctx: int

    def __post_init__(self):
        if not 1 <= self.ctx <= 15:
            raise ValueError("split native cache reads into at most 15 tokens per VC launch")

    @property
    def rows(self):
        return self.ctx * 16

    @property
    def shift(self):
        return (self.rows - 1).bit_length() + 4

    @property
    def slot(self):
        return LINE << self.shift


def microcode():
    signed = """
@decode_i8_plane
CONST s0 0
CONST s1 0x3f80
CONST s2 0xbf80
EXEC s1 s1 s1 s0 12 0 0
CONST s4 0x3f80
EXEC s2 s2 s4 s0 12 0 0
EXEC s4 s1 s1 s0 3 0 0
CONST s3 0x8000
EXEC s3 s1 s2 s3 4 0 0
CONST s6 0x4b40
LOOP work
LOAD v0 0
LOAD s7 1
EXEC v0 v0 s7 s0 4 0 0
EXEC v1 v0 s3 s0 3 0 0
EXEC v2 v1 s1 s0 3 0 0
EXEC v1 v1 s2 v2 4 0 0
EXEC v3 v1 s2 s0 4 0 0
EXEC v0 v0 s4 s0 4 0 0
LOOP 7
EXEC v1 v0 s3 s0 3 0 0
EXEC v2 v1 s1 s0 3 0 0
EXEC v1 v1 s2 v2 4 0 0
EXEC v3 v3 s4 v1 4 0 0
EXEC v0 v0 s4 s0 4 0 0
AGAIN
EXEC v3 v3 s6 s0 3 0 0
EXEC v3 v3 s6 s0 11 0 0
STORE v3 2
AGAIN
END
"""
    transpose = """
@transpose_scale
CONST s0 0
LOOP work
LOAD v0 3
LOAD v1 4
EXEC s1 v0 v1 s0 9 0 0
EXEC v4 s0 s0 s0 3 0 0
LOOP 16
LOAD v0 0
LOAD v1 1
EXEC s2 v0 v1 s0 9 0 0
LOAD v2 2
EXEC v3 s2 v2 s0 14 0 0
EXEC v4 v4 v3 s0 0 0 0
AGAIN
EXEC v4 v4 s1 s0 1 0 0
STORE v4 5
AGAIN
END
"""
    return {name: assemble(source)[0] for name, source in
            (("unpack", signed), ("transpose", transpose))}


def _rect(g, q, ext, local, n, stride, pitch, planes=1, plane_stride=0, plane_pitch=0, *, span=LINE):
    """A checked native TMA read, allowing broadcast of immutable source bytes."""
    fields = (ext, local, stride, pitch, plane_stride, plane_pitch, span)
    extent = span + (n-1)*pitch
    if (q not in (0, 1) or any(x < 0 or x % LINE for x in fields)
            or not (1 <= n <= 4096 and 1 <= planes <= 4096 and 0 < span <= 65536)
            or n > 1 and pitch < span or planes > 1 and plane_pitch < extent
            or any(x >= 1 << 22 for x in (pitch, plane_pitch))
            or any(x >= 1 << 24 for x in (stride, plane_stride))
            or local + extent + (planes-1)*plane_pitch > 2 << 20
            or ext + span + (n-1)*stride + (planes-1)*plane_stride > getattr(g,'aperture',APERTURE)):
        raise ValueError("invalid broadcast DMA geometry")
    desc = tma(DDR + ext, 0, local, span//LINE)
    desc |= (n-1)<<114 | (planes-1)<<126 | stride<<138 | plane_stride<<162
    desc |= pitch<<186 | plane_pitch<<208
    g.issue(q, desc)


def planes(blob, head):
    """Independent int8 sign-extension oracle ordered as the first VC output."""
    codes = np.frombuffer(blob, "i1").reshape(-1, RECORD)[:, head * DIM:(head+1) * DIM]
    return codes.reshape(-1, 4, 16, 4).transpose(0, 1, 3, 2).astype("<f4").tobytes()


def constants():
    shifts = b"".join(struct.pack("<I", 1 << k).ljust(LINE, b"\0") for k in (24, 16, 8, 0))
    pick, scatter = [], []
    for group in range(4):
        for lane in range(16):
            pick.append(struct.pack("<16f", *(float(i == 4*group+lane//4) for i in range(16))))
            scatter.append(struct.pack("<16I", *(int(i != lane) for i in range(16))))
    return shifts, b"".join(pick), b"".join(scatter)


def unpack_head(graph, pc, ext, blob, head):
    """Decode one cache head over validated tokens, using only native KV input."""
    if not 0 <= head < HEADS or len(blob) % RECORD:
        raise ValueError("invalid packed cache head")
    x = Layout(len(blob)//RECORD)
    gold = decode(blob)
    shifts, pick, scatter = constants()
    shift_addr = graph.external(shifts)
    pick_addr = graph.external(pick)
    scatter_addr = graph.external(scatter)
    lane_mask = graph.external(struct.pack("<16f", *(float(i == head) for i in range(16))))
    tight = LINE << ((x.rows - 1).bit_length())
    for token in range(x.ctx):
        _rect(graph, 0, ext + token*RECORD + head*DIM, SRAM+token*1024, 4, 0, LINE, 4, LINE, 256)
    _rect(graph, 1, shift_addr, SRAM+tight, 4, LINE, LINE, x.ctx*4, 0, 256)
    graph.sync(3)
    graph.vc(pc["unpack"], x.rows, SRAM, (x.rows-1).bit_length())
    graph.sync(16)
    intermediate = graph.output(planes(blob, head))
    graph.tma(2, intermediate, SRAM+2*tight, x.rows*LINE)
    graph.sync(4)

    # For each 64-byte native block the four source planes are reread from
    # scratch DDR in the order required by 16 contiguous FP32 output lanes.
    for block in range(x.ctx*4):
        _rect(graph, 0, intermediate+block*256, SRAM+block*4096,
              4, LINE, LINE, 16, 0, 256)
    _rect(graph, 1, pick_addr, SRAM+x.slot, 64, LINE, LINE, x.ctx*4, 0, 4096)
    _rect(graph, 1, scatter_addr, SRAM+2*x.slot, 64, LINE, LINE, x.ctx*4, 0, 4096)
    _rect(graph, 1, ext+1024, SRAM+3*x.slot, 16, 0, 1024, x.ctx, RECORD, 16384)
    _rect(graph, 1, lane_mask, SRAM+4*x.slot, x.rows, 0, 1024)
    graph.sync(3)
    graph.vc(pc["transpose"], x.rows, SRAM, x.shift, 4)
    graph.sync(16)
    out = graph.output(np.ascontiguousarray(gold[:, head]).tobytes())
    graph.tma(2, out, SRAM+5*x.slot, LINE, x.rows, LINE, 1024)
    graph.sync(4)
    return out
