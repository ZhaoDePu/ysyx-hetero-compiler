"""Emit a real Gen2.1 grouped QKV with one NPC program, two TMA banks and no SC."""
import argparse
import ctypes as ct
import hashlib
import json
import mmap
import struct
from pathlib import Path

import numpy as np

from firmware.gen2_npc.build import HEADER, link_text, push, tma
from tools.gen2_pack import FORMATS, pack
from tools.vc_asm import assemble
from tools.c29.sc_vectors import ptr, setup, i48

QKV = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
DDR = 0x800000000
ACT = 0x20000
OUT = 0x180000
BANKS = (0x080000, 0x100000)
PITCH = 65536
OUTPUT_OFFSET = 0x1000000


def descriptor(fmt, group, groups, bank, rows=1):
    if fmt not in (1, 2) or group not in (32, 64) or not 1 <= groups <= 1024:
        raise ValueError("unsupported QKV geometry")
    b_bytes = group * 8
    stride = (192 + 2 * b_bytes) // 64
    out = OUT + bank * 128
    addresses = [BANKS[bank], ACT, BANKS[bank]+192, BANKS[bank]+192+b_bytes, out]
    d = sum(base << (22*i) for i, base in enumerate(addresses))
    d |= rows << 110
    d |= 1 << 115
    d |= (group.bit_length()-6) << 116
    wire = FORMATS[fmt]
    d |= (wire | (wire << 3)) << 118
    d |= (10 if fmt == 2 else 0) << 124
    d |= 254 << 130
    d |= 7 << 158  # EXT / dense_b4 / out_s32
    d |= 3 << 161  # 4 read credits
    d |= (groups - 1) << 163
    for first, step in zip((173, 185, 197, 209), (stride, group//8, stride, stride)):
        d |= step << first
    return d


def dense_group(codes, scales, zeros, act_scale):
    """B0 and B1 each share a 64B aligned pitch for two consecutive 32B K4 halves."""
    data = pack(zeros, 4).tobytes().ljust(64, b"\0")
    data += np.asarray(scales, dtype="<u2").tobytes()
    data += struct.pack("<H", act_scale).ljust(64, b"\0")
    for col in (0, 16):
        # Existing native half-lines contain these same 2 bytes per output lane,
        # ordered by K4, but would be padded by 32 bytes per K4.
        data += codes[col:col+16].reshape(16, -1, 2).transpose(1, 0, 2).tobytes()
    return data


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    c, r = setup(args.ref, args.c26_lib)
    record_path = args.c26/"models"/args.model/f"f{args.format}"
    rec = json.loads(record_path.with_suffix(".json").read_text())["matrices"][QKV]
    oc, length, group = (rec[k] for k in ("rows", "columns", "group"))
    if oc % 32 or length % group:
        raise ValueError("QKV dimension is not VQ tile aligned")
    count, groups = oc//32, length//group
    if count*PITCH > OUTPUT_OFFSET:
        raise ValueError("input/output footprints overlap")
    if args.limit < 0:
        raise ValueError("tile limit must be nonnegative")
    if args.limit:
        count = min(count, args.limit)
    fmt = args.format
    sizes = 192+2*group*8
    if sizes * groups > PITCH:
        raise ValueError("weight window will overflow its 64 KiB Bank arena")
    act_length = length//8*64
    src = args.c28/"decode"/"gold"/args.model/f"f{fmt}"/"L0.npz"
    with np.load(src) as z:
        act = np.ascontiguousarray(z["normalized"], dtype=np.float32)
        expected = np.ascontiguousarray(z["conv"][:, -1], dtype=np.float32)
    with record_path.with_suffix(".vpack").open("rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
    raw = np.ndarray((groups, oc, group//2), np.uint8, buffer=mm, offset=rec["packed"])
    ws = np.ndarray((groups, oc), "<u2" if fmt == 1 else "u1", buffer=mm, offset=rec["scale"])
    zp = (np.ndarray((groups, oc), np.uint8, buffer=mm, offset=rec["zero"]) if fmt == 1
          else np.zeros((groups, oc), np.uint8))
    golden = np.empty_like(expected)
    r.c26_project(ptr(raw), ptr(ws), ptr(zp) if fmt == 1 else None,
                  oc, length, fmt, group, ptr(act), ptr(golden))
    if golden.tobytes() != expected.tobytes():
        raise ValueError("QKV source and official checkpoint CPU golden differ")
    a8 = np.zeros((groups, group), np.int8)
    scales = [c.c29_activation(ptr(act[g*group:(g+1)*group]), ptr(a8[g]), group)
              for g in range(groups)]
    panels = np.zeros((length//8, 64), np.int8)
    panels[:, :8] = a8.reshape(-1, 8)
    args.out.mkdir(parents=True, exist_ok=True)
    fp32 = np.zeros(32*count, np.float32)
    fixed = np.zeros(32*count, dtype="<i4")
    checked = np.empty(192, np.uint8)
    with (args.out/"ddr_init.bin").open("wb") as blob:
        blob.write(panels.tobytes())
        for t in range(count):
            blob.seek((t+1)*PITCH)
            sl = slice(32*t, 32*(t+1))
            acc = np.zeros(32, np.int64)
            for g in range(groups):
                codes = raw[g, sl]
                scale = ws[g, sl].astype("<u2")
                zeros = zp[g, sl]
                clipped = c.c29_partial(ptr(codes), ptr(scale), ptr(zeros), ptr(a8[g]),
                                        scales[g], fmt, group, ptr(checked))
                if clipped:
                    raise ValueError("per-group s48 overflow needs an independent wide proof")
                acc = np.clip(acc + i48(checked), -(1 << 47), (1 << 47)-1)
                blob.write(dense_group(codes, scale, zeros, scales[g]))
            fixed[sl] = np.clip(acc, np.iinfo(np.int32).min, np.iinfo(np.int32).max)
            fp32[sl] = fixed[sl].astype(np.float32) * np.float32(2.0**-16)
    if fp32.tobytes() != expected[:32*count].tobytes():
        raise ValueError("s32 final scaling mismatches frozen CPU reference")
    result = fixed.tobytes()
    if args.vc_bridge:
        if fixed.min() < -(1 << 22) or fixed.max() >= 1 << 22:
            raise ValueError("Q16 lane out of checked VC conversion range")
        (args.out/"golden.s32").write_bytes(result)
        result = fp32.tobytes()
    (args.out/"ddr_expected.bin").write_bytes(result)
    (args.out/"golden.fp32").write_bytes(fp32.tobytes())
    np.asarray(fixed[::32], dtype="<i4").tofile(args.out/"mailbox_expected.bin")
    code = link_text(args.npc)
    records = [
        push(0, tma(DDR, 0, ACT, act_length//64)),
        push(0, tma(DDR, 0, BANKS[0], sizes*groups//64)),
        push(1, tma(DDR, 0, BANKS[1], sizes*groups//64)),
        push(3, descriptor(fmt, group, groups, 0), ((0,1,True),)),
        push(3, descriptor(fmt, group, groups, 1), ((1,1,True),)),
        push(2, tma(DDR, OUTPUT_OFFSET, OUT, count*2)),
    ]
    vc = bytes(4)
    vc_records = []
    if args.vc_bridge:
        # Two <256-vector jobs convert contiguous 64-byte lines in place.
        vc, _ = assemble(Path(__file__).with_name("projection_q16.vcs").read_text())
        for start in range(0,count*2,192):
            n = min(192,count*2-start)
            vc_job = n<<9 | 0xffff<<18 | (OUT+start*64)<<34 | 8<<56
            vc_records.append(push(4,vc_job))
        if len(vc_records) > 2:
            raise ValueError("projection VC template supports at most 384 lines")
    image = code.ljust(HEADER, b"\0")+b"".join(records)+struct.pack("<I",count)
    if args.vc_bridge:
        image += struct.pack("<I",len(vc_records))+b"".join(vc_records)
    image += bytes((-len(image)) % 64)
    (args.out/"npc.bin").write_bytes(image)
    (args.out/"vc.bin").write_bytes(vc)
    manifest = dict(model=args.model,format=fmt,output_offset=OUTPUT_OFFSET,output_bytes=fixed.nbytes,
                    ddr_base=DDR,ddr_input_bytes=(args.out/"ddr_init.bin").stat().st_size,
                    source_activation_npz_sha256=digest(src),input_offset=0,
                    group=group,groups=groups,tiles=count,full_qkv=count*32==oc,
                    push_count=2*count+2+len(vc_records),ld0=1+(count+1)//2,ld1=count//2,tc=count,st=1,vc=len(vc_records),sc=0,
                    tcm_bytes=len(image),code_bytes=len(code),window_pitch=PITCH,
                    window_dma_bytes=sizes*groups,valid_output_rows=count*32,
                    tiles_per_launch=count,starts=1,tc_credits=4,mailbox_consumptions=count,
                    golden_sha256=digest(args.out/"ddr_expected.bin"),
                    golden_fp32_sha256=digest(args.out/"golden.fp32"))
    if args.vc_bridge:
        manifest["s32_range"] = [int(fixed.min()),int(fixed.max())]
        manifest["vc_bytes"] = len(vc)
    (args.out/"case.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(manifest,separators=(",",":")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("c26","c28","ref","c26_lib","npc","out"):
        p.add_argument(key,type=Path)
    p.add_argument("--model", choices=("2B","0.8B"), default="2B")
    p.add_argument("--format", type=int,choices=(1,2),default=1)
    p.add_argument("--limit", type=int,default=0)
    p.add_argument("--vc-bridge", action="store_true", help="requires the PROJECTION_BRIDGE NPC build")
    run(p.parse_args())
