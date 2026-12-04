"""Execute the real Layer 0 FFN as one frozen-Tile program with no SC."""
import argparse
from collections import Counter
import ctypes as ct
from pathlib import Path
import struct

import numpy as np

from firmware.gen2_npc.build import HEADER, fence, link_text, push
from tools.c30.schedule import tc, transfer
from tools.c31.layer_table import HEADER as C31_HEADER, LAYER, MATRIX
from tools.c31.layers import ROOT, macro
from tools.c32.cast import FAST_MIN, FAST_MAX, program as cast
from tools.c32.g64_tile import CFG, TC_OUT, VC
from tools.c33.model_projections import PITCH, WEIGHT
from tools.c33.quant import LINE, Layout, Oracle, program
from tools.c33.quant_case import QUANT, DDR, constant_moves, fixture, vc_descriptor
from tools.vc_asm import assemble

RESULT = 0x1400000
LIVE = VC - 0x1000


def layer_matrices(blob, layer):
    magic, version, count, lo, mat, aux, windows, hidden, inter, vocab, ctx, nmat, naux, *_ = (
        C31_HEADER.unpack_from(blob))
    if (magic, version, count, vocab) != (b"C31L", 1, 25, 248320) or (hidden,inter) not in ((1024,3584),(2048,6144)):
        raise ValueError("expected a supported native Qwen3.5 C31L layer table")
    if not (lo == C31_HEADER.size and mat == lo+count*LAYER.size and aux == mat+nmat*MATRIX.size
            and windows == aux+8*naux and len(blob) == windows+32 and 0 <= layer < 24 and ctx in (128, 2048)):
        raise ValueError("invalid C31L table extents")
    ordinal, kind, start, length, *_ = LAYER.unpack_from(blob, lo+layer*LAYER.size)
    if ordinal != layer or length != (8 if kind == 0 else 7) or start+length > nmat:
        raise ValueError("invalid C31L layer row")
    rows = [MATRIX.unpack_from(blob, mat+i*MATRIX.size) for i in range(start, start+length)]
    for offset, size, n, k, g, wire in rows:
        if ((g, wire) != (64, 2) or offset % 4096 or n % 32 or k % 64
                or size != n//32*(k//64)*1152):
            # The two DeltaNet scalar heads use 16 rows with padding.
            if not (kind == 0 and n == 16 and k == hidden and g == 64 and
                    wire == 2 and offset % 4096 == 0 and size == k//64*1152):
                raise ValueError("unsupported projection row")
    return rows


def selected_ffn(blob, layer):
    rows = layer_matrices(blob, layer)[-3:]
    if [row[2:4] for row in rows] != [(3584, 1024), (3584, 1024), (1024, 3584)]:
        raise ValueError("inconsistent C31L FFN matrix geometry")
    return rows


class Graph:
    def __init__(self, raw):
        self.raw = raw
        self.init = bytearray()
        self.records = []
        self.gold = bytearray()
        self.mail = bytearray()
        self.counts = Counter()
        self.stages = []

    def external(self, data, alignment=LINE):
        start = (len(self.init)+alignment-1)//alignment*alignment
        if start+len(data) > RESULT:
            raise ValueError("immutable and scratch DDR ranges intersect")
        self.init.extend(bytes(start-len(self.init)))
        self.init.extend(data)
        return start

    def output(self, data):
        start = RESULT+len(self.gold)
        self.gold.extend(data)
        return start

    def issue(self, q, descriptor):
        self.counts[q] += 1
        self.records.append(push(q, descriptor))

    def sync(self, mask):
        self.records.append(fence(mask))

    def tma(self, q, ext, memory, n, rows=1, es=0, ls=0):
        op = transfer("graph", q, DDR+ext, memory, n, rows, es, ls)
        self.issue(q, op.descriptor)

    def vc_word(self, pc, n, local, shift, outer=0):
        return vc_descriptor(pc, n, local, shift, outer)

    def vc(self, pc, n, local, shift, outer=0):
        self.issue(4, self.vc_word(pc, n, local, shift, outer))

    def quant(self, values, storage, pc):
        groups = values.size//64
        if values.size % 64 or not np.isfinite(values).all() or np.abs(values).max() > 128:
            raise ValueError("FFN fixture outside the VC quantization domain")
        layout = Layout(groups)
        if QUANT+layout.size > WEIGHT:
            raise ValueError("quant overlaps weight window")
        constants = layout.constants()
        loc = QUANT+layout.offset(3)
        ext = self.external(constants)
        for job in constant_moves(1, DDR+ext, loc, len(constants)):
            self.issue(1, job.descriptor)
        fp = values.tobytes()
        source = self.output(fp)
        self.tma(2, source, storage, len(fp))
        self.sync(4)
        self.tma(0, source, QUANT, LINE, len(fp)//LINE, LINE, 2*LINE)
        self.sync(3)
        self.vc(pc, groups, QUANT, layout.shift, 3)
        self.sync(16)
        scales = b"".join(struct.pack("<I", Oracle.from_values(values[k:k+64]).half).ljust(LINE, b"\0")
                          for k in range(0, len(values), 64))
        ext = self.output(scales)
        self.tma(2, ext, QUANT+layout.offset(2), LINE, groups, LINE, 8*LINE)
        self.sync(4)
        self.tma(0, ext, CFG+128, LINE, groups, LINE, 192)
        self.sync(1)
        return QUANT+layout.offset(1)

    def project(self, name, image, row, x, act, cast_entry):
        offset, size, n, k, g, _ = row
        groups, tiles = k//g, n//32
        stride = 1152*groups
        image.seek(offset)
        weights = image.read(size)
        if len(weights) != size or stride > PITCH or len(x) != k:
            raise ValueError("invalid dense matrix extent")
        begin = -1
        for t in range(tiles):
            first = self.external(weights[t*stride:(t+1)*stride], PITCH)
            if begin == -1:
                begin = first
            elif first != begin + t*PITCH:
                raise ValueError("nonuniform immutable weight window stride")
        raw = np.empty(n, "<i4")
        self.raw(ct.create_string_buffer(weights), n, k, g, x.ctypes.data, raw.ctypes.data)
        if int(raw.min()) < FAST_MIN or int(raw.max()) > FAST_MAX:
            raise ValueError("FFN fixture outside fast I2F range")
        self.mail.extend(raw[::32].tobytes())
        gold = raw.astype("<f4") * np.float32(2**-16)
        out = self.output(gold.tobytes())
        self.stages.append(dict(name=name, output_channels=n, tiles=tiles,
                                dense_offset=offset, output_ddr=out,
                                s32_min=int(raw.min()), s32_max=int(raw.max())))
        job = tc(name, 1, g, groups,
                 dict(weight=[WEIGHT, WEIGHT+stride], configuration=[CFG, CFG+groups*192],
                      b0_stride_lines=18, b1_stride_lines=18), TC_OUT).descriptor
        job = (job & ~(((1 << 22)-1) << 22)) | act << 22
        header = struct.pack("<I", tiles).ljust(52, b"\0") + struct.pack("<I", 5) + bytes(8)
        self.records.extend((header,
                             push(0, transfer(name, 0, DDR+begin, WEIGHT, stride).descriptor),
                             push(1, transfer(name, 1, DDR+begin+1024, CFG, 128,
                                              groups, 1152, 192).descriptor),
                             push(3, job)))
        self.counts.update({0: tiles, 1: tiles, 3: tiles})
        self.vc(cast_entry, tiles, TC_OUT, 10, 2)
        self.vc(cast_entry, tiles, TC_OUT+LINE, 10, 2)
        self.sync(16)
        self.tma(2, out, TC_OUT, 128, tiles, 128, 256)
        self.sync(4)
        return out, gold

    def image(self, obj):
        text = link_text(obj)
        begin = HEADER+LINE
        end = begin+sum(map(len, self.records))
        if end > 16384 or any(len(rec) != LINE for rec in self.records):
            raise ValueError("NPC chain exceeds 16 KiB TCM")
        header = struct.pack("<II", begin, end).ljust(LINE, b"\0")
        return text.ljust(HEADER, b"\0") + header + b"".join(self.records)


def make(table, weights, captured, proj_lib, obj, out, layer, part):
    directory = table.read_bytes()
    if part == "attention-input" and layer != 3:
        raise ValueError("attention input fixture requires Layer 3")
    rows = selected_ffn(directory, layer) if part == "ffn" else layer_matrices(directory, layer)[:3]
    x = np.load(captured)
    host = ct.CDLL(str(proj_lib))
    raw = host.c32_native_w4_raw
    raw.argtypes = [ct.c_void_p, ct.c_uint, ct.c_uint, ct.c_uint, ct.c_void_p, ct.c_void_p]
    raw.restype = None
    graph = Graph(raw)
    with weights.open("rb") as packed:
        norm, _ = assemble((ROOT / "tools/c31/rms.vcs").read_text())
        quant = program()
        fpcast, _ = cast("fast")
        silu, _ = assemble(macro(ROOT / "firmware/gen2_npc/vc_wave2b.vcs", "swiglu", True))
        residual, _ = assemble("\n".join(("@residual", "LOOP work", "LOAD v0 0", "LOAD v1 1",
                                           "EXEC v2 v0 v1 s0 0 0 0", "STORE v2 2", "AGAIN", "END")))
        quant_pc = len(norm)//4
        cast_pc = quant_pc+len(quant)//4
        silu_pc = cast_pc+len(fpcast)//4
        residual_pc = silu_pc+len(silu)//4
        micro = norm+quant+fpcast+silu+residual
        if len(micro) > 2048:
            raise ValueError("VC microcode exceeds 2 KiB SRAM")

        attention_input = part == "attention-input"
        residual_in = np.ascontiguousarray(x["layer_input" if attention_input else "post_attention"], "<f4")
        normed = np.ascontiguousarray(x["normalized" if attention_input else "ffn_normalized"], "<f4")
        gamma = np.ascontiguousarray(x["input_gamma" if attention_input else "post_attn_gamma"], "<f4")
        size = len(residual_in)*4
        layout = (residual_in.tobytes() + gamma.tobytes() + bytes(size) +
                  struct.pack("<f", 1e-6).ljust(size, b"\0") +
                  struct.pack("<f", 1/len(residual_in)).ljust(LINE, b"\0"))
        inp = graph.external(layout)
        graph.tma(0, inp, LIVE, len(layout))
        graph.sync(1)
        graph.vc(0, len(residual_in)//16, LIVE, 6)
        graph.sync(16)
        qa = graph.quant(normed, LIVE+2*size, quant_pc)
        if attention_input:
            if [r[2:4] for r in rows] != [(4096, 1024), (512, 1024), (512, 1024)]:
                raise ValueError("inconsistent Q/gate, K, V geometry")
            for label, row in zip(("Q+gate", "K", "V"), rows):
                graph.project(label, packed, row, normed, qa, cast_pc)
            fixture(out, graph.image(obj), micro, bytes(graph.init), bytes(graph.gold), graph.counts,
                    output_offset=RESULT, mailbox=bytes(graph.mail), projection_stages=graph.stages,
                    projection_bytes=5120*4, c31l_layer=layer, scope="RMSNorm and full Q+gate/K/V")
            return
        g_ext, gate = graph.project("Gate", packed, rows[0], normed, qa, cast_pc)
        u_ext, up = graph.project("Up", packed, rows[1], normed, qa, cast_pc)
        product = np.ascontiguousarray(x["swiglu_product"], "<f4")
        if gate.tobytes() != x["swiglu_gate"].tobytes() or up.tobytes() != x["swiglu_up"].tobytes():
            raise ValueError("golden weights or captured SwiGLU input changed")
        nff = len(gate)*4
        sw_size = 16384
        graph.tma(0, g_ext, LIVE, nff)
        graph.tma(1, u_ext, LIVE+sw_size, nff)
        graph.sync(3)
        graph.vc(silu_pc, len(gate)//16, LIVE, 8)
        graph.sync(16)
        qa = graph.quant(product, LIVE+2*sw_size, quant_pc)
        down_ext, down = graph.project("Down", packed, rows[2], product, qa, cast_pc)
        graph.tma(0, inp, LIVE, size)
        graph.tma(1, down_ext, LIVE+size, size)
        graph.sync(3)
        graph.vc(residual_pc, len(down)//16, LIVE, 6)
        graph.sync(16)
        final = np.ascontiguousarray(residual_in+down, "<f4")
        if final.tobytes() != x["layer_out"].tobytes():
            raise ValueError("mismatch with full Wave2 FFN reference")
        final_at = graph.output(final.tobytes())
        graph.tma(2, final_at, LIVE+2*size, size)
        fixture(out, graph.image(obj), micro, bytes(graph.init), bytes(graph.gold), graph.counts,
                output_offset=RESULT, mailbox=bytes(graph.mail), projection_stages=graph.stages,
                final_ddr=final_at, final_bytes=size, c31l_layer=layer, complete_ffn=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("table", "weights", "captured", "proj_lib", "obj", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--layer", type=int, choices=(0, 3), default=0)
    p.add_argument("--part", choices=("ffn", "attention-input"), default="ffn")
    make(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
