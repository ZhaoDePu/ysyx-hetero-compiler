"""Build live zero-SC projection chains against the unchanged C32 oracles."""
import argparse
from collections import Counter
from dataclasses import replace
import ctypes as ct
import json
from pathlib import Path
import struct

import numpy as np

from firmware.gen2_npc.build import HEADER, fence, link_text, push
from tools.c27.waits import Access, Command, encode_firmware
from tools.c28.plan import make_image
from tools.c30.schedule import tc, transfer
from tools.c32.cast import FAST_MIN, FAST_MAX, program as cast
from tools.c32.g64_tile import B3, CFG, TC_OUT, VC
from tools.c33.quant import LINE, Layout, Oracle, program
from tools.c33.quant_case import QUANT, DDR, OUTPUT, constant_moves, fixture, vc_descriptor

WEIGHT = 0xb0000
PITCH = 65536


def make(c32, c31, mode, out, record, procedure, native):
    down = mode != "qkv"
    first_tile = mode == "down-first"
    front = "SwiGLU" if down else "RMSNorm"
    original = c32 / ("g64-swiglu-tile" if down else "g64-full-qkv")
    if down:
        with np.load(c32 / "swiglu-wave2-capture.npz") as sample:
            activation = np.ascontiguousarray(sample["swiglu_product"], dtype="<f4")
        model = c32 / "models" / "0.8B-f1-gen21.bin"
        matrices = json.loads(model.with_suffix(".json").read_bytes())["matrices"]
        m = matrices["model.language_model.layers.0.mlp.down_proj.weight"]
        tiles = 1 if first_tile else m["rows"]//32
        front_in = 0xd000
        size_shift = 8
        initial = bytearray((original / "ddr_init.bin").read_bytes()[:front_in])
    else:
        activation = np.fromfile(c31 / "layer-stages/l0-rms/vc-oracle-slot2.bin", "<f4")
        tiles = 192
        front_in = 0x6000
        size_shift = 6
        initial = bytearray((original / "ddr_init.bin").read_bytes())
    groups = activation.size//64
    if activation.size != groups*64 or not np.isfinite(activation).all() or np.max(np.abs(activation)) > 128:
        raise ValueError("unsupported frozen VC activation")
    if 1152*groups > PITCH:
        raise ValueError("dense group window exceeds 64 KiB")
    if down:
        with model.open("rb") as weights:
            weights.seek(m["offset"])
            for tile in range(tiles):
                part = weights.read(1152*groups)
                if len(part) != 1152*groups:
                    raise ValueError("short weight tile")
                start = (tile+1)*PITCH
                initial.extend(bytes(start-len(initial)))
                initial.extend(part)
    layout = Layout(groups)
    if QUANT + layout.size > WEIGHT:
        raise ValueError("quant workspace and weight slot overlap")
    const_at = (len(initial)+LINE-1)//LINE*LINE
    initial.extend(bytes(const_at-len(initial)))
    constants = layout.constants()
    initial.extend(constants)
    if len(initial) > OUTPUT:
        raise ValueError("constant arena overlaps generated DDR")
    weight_span = 1152*groups
    if first_tile:
        projected = (original / "ddr_expected.bin").read_bytes()
        raw = np.frombuffer(projected[:128], "<i4")
    elif not down:
        projected = (original / "ddr_expected.bin").read_bytes()
        raw = np.frombuffer((original / "mailbox_expected.bin").read_bytes(), "<i4")
    else:
        library = ct.CDLL(str(native))
        project = library.c32_native_w4_raw
        project.argtypes = [ct.c_void_p, ct.c_uint, ct.c_uint, ct.c_uint,
                            ct.c_void_p, ct.c_void_p]
        project.restype = None
        weights = b"".join(initial[i*PITCH:i*PITCH+weight_span] for i in range(1, tiles+1))
        raw = np.empty(32*tiles, "<i4")
        project(ct.create_string_buffer(weights), raw.size, activation.size, 64,
                activation.ctypes.data, raw.ctypes.data)
        projected = (raw.astype("<f4") * np.float32(2**-16)).tobytes()
    if (int(raw.min()) < FAST_MIN or int(raw.max()) > FAST_MAX) and not first_tile:
        raise ValueError("fixture exceeds fast dequantization domain")
    mailbox = raw[::32].tobytes() if down else raw.tobytes()
    if len(mailbox) != tiles*4:
        raise ValueError("missing TC mailbox expectation")
    fp = activation.tobytes()
    scales = b"".join(struct.pack("<I", Oracle.from_values(activation[k:k+64]).half).ljust(LINE, b"\0")
                      for k in range(0, activation.size, 64))
    auxiliary_fp = OUTPUT + len(projected)
    auxiliary_scale = auxiliary_fp + len(fp)

    front_bin = (original / "vc.bin").read_bytes() if first_tile else (
        (c31 / "layer-stages/l0-rms/vc.bin").read_bytes() if not down else
        (c32 / "g64-swiglu-tile/vc.bin").read_bytes())
    quant_pc = len(front_bin)//4
    micro = front_bin + program()
    cast_pc = len(micro)//4
    if not first_tile:
        bin_cast, _ = cast("fast")
        micro += bin_cast
    active = QUANT + layout.offset(1)
    scale = QUANT + layout.offset(2)
    slots = (1 << size_shift)*LINE
    normalized = VC+2*slots
    count = Counter()
    prefix = []
    phases = []

    def tm(q, ext, loc, span, rows=1, es=0, ls=0):
        return transfer("copy", q, DDR+ext, loc, span, rows, es, ls)

    def add_dma(job):
        prefix.append(push(job.cmd.queue, job.descriptor))
        count[job.cmd.queue] += 1
        phases.append((replace(job.cmd, name=f'{job.cmd.name}-{len(phases)}'), job.descriptor))

    def add_vc(desc, footprint):
        prefix.append(push(4, desc))
        count[4] += 1
        phases.append((Command(f"vc-{len(phases)}", 4, footprint), desc))

    def sync(qmask):
        prefix.append(fence(qmask))

    add_dma(tm(0, 0, B3, front_in))
    for op in constant_moves(1, DDR+const_at, QUANT+layout.offset(3), len(constants)):
        add_dma(op)
    sync(1)
    add_vc(vc_descriptor(0, activation.size//16, VC, size_shift),
           (Access("sram", B3, front_in), Access("sram", normalized, len(fp), True)))
    sync(16)
    add_dma(tm(2, auxiliary_fp, normalized, len(fp)))
    sync(4)
    # Odd lines need no input because the VC reuses the preceding even
    # line's bytes. The 128 B stride places data for each even line only.
    add_dma(tm(0, auxiliary_fp, QUANT, LINE, len(fp)//LINE, LINE, 2*LINE))
    sync(3)
    add_vc(vc_descriptor(quant_pc, groups, QUANT, layout.shift, 3), (
        Access("sram", QUANT, 2*len(fp)), Access("sram", QUANT+layout.offset(3), len(constants)),
        Access("sram", active, groups*512, True), Access("sram", scale, layout.slot_bytes, True)))
    sync(16)
    add_dma(tm(2, auxiliary_scale, scale, LINE, groups, LINE, 8*LINE))
    sync(4)
    add_dma(tm(0, auxiliary_scale, CFG+128, LINE, groups, LINE, 192))
    sync(1)

    native_tc = tc("G64/W4", 1, 64, groups,
                   dict(weight=[WEIGHT, WEIGHT+weight_span], configuration=[CFG, CFG+groups*192],
                        b0_stride_lines=18, b1_stride_lines=18), TC_OUT)
    td = (native_tc.descriptor & ~(((1 << 22)-1) << 22)) | active << 22
    if first_tile:
        # The same three public C32 audit regions, with two more exact
        # scratch regions needed for the VC/TMA rearrangement.
        add_dma(tm(0, PITCH, WEIGHT, weight_span))
        add_dma(tm(1, PITCH+1024, CFG, 128, groups, 1152, 192))
        moved = Command("tc", 3, (Access("sram", active, groups*512),
                                  Access("sram", WEIGHT, weight_span),
                                  Access("sram", CFG, groups*192),
                                  Access("sram", TC_OUT, 128, True)))
        phases.append((moved, td))
        count[3] += 1
        for job in (tm(2, OUTPUT, TC_OUT, 128),
                    tm(2, OUTPUT+128, active, groups*512),
                    tm(2, OUTPUT+128+groups*512, CFG, groups*192)):
            add_dma(job)
        image = make_image(link_text(record), encode_firmware(
            [cmd for cmd, _ in phases], [desc for _, desc in phases]))
    else:
        templates = [
            push(0, tm(0, PITCH, WEIGHT, weight_span).descriptor),
            push(1, tm(1, PITCH+1024, CFG, 128, groups, 1152, 192).descriptor),
            push(3, td),
            push(4, vc_descriptor(cast_pc, tiles, TC_OUT, 10, 2)),
            push(4, vc_descriptor(cast_pc, tiles, TC_OUT+LINE, 10, 2)),
            push(2, tm(2, OUTPUT, TC_OUT, 128, tiles, 128, 256).descriptor),
        ]
        count.update({0: tiles, 1: tiles, 2: 1, 3: tiles, 4: 2})
        text = link_text(procedure)
        template_base = HEADER+LINE*(1+len(prefix))
        header = struct.pack("<II", tiles, template_base).ljust(LINE, b"\0")
        image = text.ljust(HEADER, b"\0") + header + b"".join(prefix + templates)
        if len(image) > 16384:
            raise ValueError("procedure and immutable template exceed TCM")
    fixture(out, image, micro, bytes(initial), projected+fp+scales, count,
            mailbox=mailbox, groups=groups, projection_bytes=len(projected), packed_tiles=tiles,
            scratch_norm_bytes=len(fp), scratch_scale_bytes=len(scales),
            front=front, max_fp32_activation=float(np.max(np.abs(activation))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("qkv", "down-first", "down-full"))
    for key in ("c32", "c31", "out", "record", "procedure", "native"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    make(**vars(a))


if __name__ == "__main__":
    main()
