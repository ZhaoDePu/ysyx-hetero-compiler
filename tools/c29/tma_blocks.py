"""C29 native TC superblocks and ping-pong TMA planning for frozen P2B.

Each job record holds three 64B config lines and contiguous native B0 and
B1 panels. Config line 2 is reserved for the live per-group activation scale.
Inputs are read from the group-major C26 weight image without expanding a
model-sized copy. A block alternates between independent SRAM banks. Each
bank must remain owned by its last consumer until consumption retires.
"""
import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import mmap
from pathlib import Path
import re
import struct

import numpy as np

from firmware.gen2_npc.build import tma
from tools.gen2_pack import FORMATS, pack, unpack

PAGE = 4096
BEAT = 64
BANK_BASES = (0x080000, 0x100000)
STATE_OFFSET = 0x10000
STATE_ROWS = 2048
STATE_ROW_BYTES = 512
CONFIG_BYTES = 3 * BEAT
QKV = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"


def ceildiv(n, d):
    return (n + d - 1) // d


@dataclass(frozen=True)
class Geometry:
    rows: int
    columns: int
    group: int
    fmt: int

    def __post_init__(self):
        groups = {0: (128,), 1: (32, 64), 2: (32,)}
        if self.rows < 1 or self.columns < 1 or self.group not in groups.get(self.fmt, ()):
            raise ValueError("unsupported native TC geometry")
        if self.columns % self.group:
            raise ValueError("incomplete K group")

    @property
    def k_groups(self):
        return self.columns // self.group

    @property
    def jobs(self):
        return ceildiv(self.rows, 32) * self.k_groups

    @property
    def native_bytes(self):
        return (self.group // 4) * BEAT

    @property
    def job_bytes(self):
        return CONFIG_BYTES + 2 * self.native_bytes

    @property
    def compact_input_bytes(self):
        # C26 W4+zp stores its per-column zp as a full byte.
        return self.rows * self.k_groups * (
            (self.group if self.fmt == 0 else self.group // 2)
            + {0: 2, 1: 3, 2: 1}[self.fmt]
        )


@dataclass(frozen=True)
class Block:
    index: int
    first_job: int
    jobs: int
    ddr_offset: int
    local: int
    bytes: int
    queue: int
    descriptor: int
    wait_before_reuse: int | None

    def jobs_from(self, geo):
        for off in range(self.jobs):
            seq = self.first_job + off
            tile, kg = divmod(seq, geo.k_groups)
            local = self.local + off * geo.job_bytes
            yield dict(output_column=tile*32, group_index=kg, config=local,
                       activation_scale=local + 2*BEAT, b0=local + CONFIG_BYTES,
                       b1=local + CONFIG_BYTES + geo.native_bytes)


def projection_blocks(geo, size, base, offset):
    """Produce ordered fixed-size physical blocks and relative reuse dependencies."""
    if size not in (32 * 1024, 64 * 1024):
        raise ValueError("expected a 32 or 64 KiB superblock")
    if min(base, offset) < 0 or (base | offset) % PAGE:
        raise ValueError("superblocks require 4 KiB DDR alignment")
    capacity = size // geo.job_bytes
    for index, first in enumerate(range(0, geo.jobs, capacity)):
        queue = index % 2
        off = offset + index*size
        local = BANK_BASES[queue]
        yield Block(index, first, min(capacity, geo.jobs - first), off, local, size,
                    queue, tma(base, off, local, size//BEAT), index-2 if index >= 2 else None)


@dataclass(frozen=True)
class StateBatch:
    index: int
    first_row: int
    rows: int
    read_offset: int
    write_offset: int
    local: int
    bytes: int
    queue: int
    load_desc: int
    store_desc: int
    wait_before_reuse: int | None


def state_batches(base, committed, shadow, rows):
    """Batch each Delta layer's DN page into 16/32 KiB read and shadow writes."""
    total = STATE_ROWS * STATE_ROW_BYTES
    if rows not in (32, 64) or min(base, committed, shadow) < 0 or (base|committed|shadow)%PAGE:
        raise ValueError("state batches require 32/64 rows and 4 KiB alignment")
    if abs(committed-shadow) < total:
        raise ValueError("committed and shadow state overlap")
    for index, first in enumerate(range(0, STATE_ROWS, rows)):
        queue = index % 2
        local = BANK_BASES[queue] + STATE_OFFSET
        read_offset = committed + STATE_ROW_BYTES*first
        write_offset = shadow + STATE_ROW_BYTES*first
        size = rows*STATE_ROW_BYTES
        yield StateBatch(index, first, rows, read_offset, write_offset, local, size, queue,
                         tma(base, read_offset, local, size//BEAT),
                         tma(base, write_offset, local, size//BEAT),
                         index-2 if index >= 2 else None)


class Projection:
    """Memory-backed views of one real weight tensor in a C26 pack."""

    def __init__(self, image, meta, key):
        rec = meta["matrices"][key]
        self.geo = g = Geometry(rec["rows"], rec["columns"], rec["group"], meta["format"])
        fmt = g.fmt
        extent = len(image)
        self.image = image
        head = struct.unpack_from("<8s14I", image)
        if (head[0] != b"VPKG2QW\0" or head[2] != g.group or head[11] != fmt
                or rec["wire"] != FORMATS[fmt]):
            raise ValueError("image header, metadata and TC format disagree")
        widths = (g.group if fmt == 0 else g.group//2, 1 if fmt == 2 else 2)
        shape = g.k_groups, g.rows
        self.codes = self.view(shape+(widths[0],), "u1", rec["packed"], rec["scale"])
        limit = rec["zero"] if fmt == 1 else rec["end"]
        self.scales = self.view(shape, "u1" if fmt == 2 else "<u2", rec["scale"], limit)
        self.zeroes = self.view(shape, "u1", rec["zero"], rec["end"]) if fmt == 1 else None
        if rec["end"] > extent:
            raise ValueError("packed tensor exceeds image")

    def view(self, shape, kind, offset, limit):
        size = np.dtype(kind).itemsize * int(np.prod(shape))
        if offset < BEAT or offset + size > limit or limit > len(self.image):
            raise ValueError("invalid tensor extent")
        return np.ndarray(shape,kind,buffer=self.image,offset=offset)

    def pack_block(self, block, activation_scales=None):
        """Generate native lines. The activation scale hole must be overwritten."""
        g = self.geo
        job = np.arange(block.jobs, dtype=np.intp) + block.first_job
        tile, group = job // g.k_groups, job % g.k_groups
        columns = tile[:,None]*32 + np.arange(32, dtype=np.intp)
        valid = columns < g.rows
        columns = np.minimum(columns, g.rows - 1)
        data = self.codes[group[:,None], columns]
        data[~valid] = 0
        if g.fmt != 0:
            data = unpack(data, 4)
        scales = self.scales[group[:,None], columns]
        scales[~valid] = 127 if g.fmt == 2 else 0x3c00
        if np.any(scales >= (255 if g.fmt == 2 else 0x7c00)):
            raise ValueError("nonfinite native weight scale")
        payload = bytearray(block.bytes)
        records = np.ndarray((block.jobs,g.job_bytes),dtype="u1",buffer=payload)
        records[:,BEAT:2*BEAT] = scales.astype("<u2").view("u1").reshape(block.jobs,BEAT)
        if self.zeroes is not None:
            zeros = self.zeroes[group[:,None],columns]
            zeros[~valid] = 0
            records[:,:16] = pack(zeros,4)
        for lane in (0,1):
            symbols = data[:,lane*16:(lane+1)*16,:].reshape(-1,16,g.group//4,4)
            symbols = symbols.transpose(0,2,1,3).reshape(block.jobs,g.group//4,BEAT)
            panel = pack(symbols, 8 if g.fmt == 0 else 4)
            start = CONFIG_BYTES+lane*g.native_bytes
            native = records[:,start:start+g.native_bytes].reshape(block.jobs,g.group//4,BEAT)
            native[:,:,:panel.shape[-1]] = panel
        if activation_scales is not None:
            bind_activation_scales(payload,block,g,activation_scales)
        return payload


def bind_activation_scales(payload, block, geo, scales):
    """Patch group-major scales in a software-owned staging block before LD."""
    data = np.asarray(scales)
    if (data.ndim!=2 or data.shape[0]!=geo.k_groups or not 1<=data.shape[1]<=8
            or data.dtype.kind not in "ui" or len(payload)!=block.bytes):
        raise ValueError("expected unsigned wire scales per K group and logical row")
    limit = 255 if geo.fmt==2 else 0x7c00
    if np.any(data<0) or np.any(data>=limit):
        raise ValueError("activation scale encoding outside native range")
    groups = (np.arange(block.jobs) + block.first_job) % geo.k_groups
    chosen = data[groups].astype("<u2").view("u1").reshape(block.jobs,-1)
    records = np.ndarray((block.jobs,geo.job_bytes),dtype="u1",buffer=payload)
    records[:,2*BEAT:3*BEAT] = 0
    records[:,2*BEAT:2*BEAT+chosen.shape[1]] = chosen


def emit_projection(args):
    meta = json.loads(args.metadata.read_text())
    args.output.mkdir()
    digest = hashlib.sha256()
    rows = []
    with args.image.open("rb") as file, mmap.mmap(file.fileno(),0,access=mmap.ACCESS_READ) as image:
        p = Projection(image,meta,args.tensor)
        with (args.output/"native.bin").open("wb") as out:
            for b in projection_blocks(p.geo,args.kib*1024,args.ddr_base,args.ddr_offset):
                payload = p.pack_block(b)
                out.write(payload)
                digest.update(payload)
                row = asdict(b)
                row["descriptor"] = hex(row["descriptor"])
                row["jobs_from_first"] = next(b.jobs_from(p.geo))
                rows.append(row)
        for kib in (32,64):
            plan = next(projection_blocks(p.geo,kib*1024,args.ddr_base,args.ddr_offset))
            sample = p.pack_block(plan)
            (args.output/f"first-{kib}k.hex").write_text("".join(
                sample[start:start+BEAT][::-1].hex()+"\n" for start in range(0,len(sample),BEAT)))
        with (args.output/"blocks.json").open("w") as index:
            json.dump(dict(tensor=args.tensor,geometry=asdict(p.geo),format_wire=FORMATS[p.geo.fmt],
                           input_pack_sha256=meta["sha256"],native_sha256=digest.hexdigest(),
                           compact_input_bytes=p.geo.compact_input_bytes,
                           native_record_bytes=p.geo.job_bytes,
                           job_order="output tile major, then K group",
                           k_fold=2,activation_scale="runtime patch at config + 128",
                           staging="a job consumes its config and B0/B1 while its block owns the bank",
                           blocks=rows),index,indent=2)
            index.write("\n")


def verify_projection(image, metadata, output):
    """Compare native L0 boundaries against the independent C25 lane builder."""
    from tools.c25.stage_tile import read_tile
    index = json.loads((output/"blocks.json").read_text())
    meta = json.loads(metadata.read_text())
    tensor = index["tensor"]
    g = Geometry(**index["geometry"])
    if g.rows % 32:
        raise ValueError("C25 byte verification requires full dual-TC output tiles")
    rec = meta["matrices"][tensor]
    total = 0
    bytes_checked = 0
    file_pos = 0
    digest = hashlib.sha256()
    with (output/"native.bin").open("rb") as file:
        for row in index["blocks"]:
            block = Block(**{k:int(v,16) if k=="descriptor" else v for k,v in
                             row.items() if k!="jobs_from_first"})
            payload = file.read(block.bytes)
            digest.update(payload)
            if len(payload)!=block.bytes:
                raise ValueError("truncated superblock")
            for j, plan in enumerate(block.jobs_from(g)):
                first = plan["output_column"]
                kg = plan["group_index"]
                attrs = [read_tile(image,rec,g.fmt,kg,first+16*lane,2,1) for lane in (0,1)]
                config = (b"".join(a["zeros"] for a in attrs).ljust(64,b"\0")
                          + b"".join(a["scales"] for a in attrs) + bytes(64))
                expected = config + b"".join(a["panels"] for a in attrs)
                pos = g.job_bytes*j
                if payload[pos:pos+g.job_bytes] != expected:
                    raise ValueError(f"C25 byte mismatch at column {first}, group {kg}")
                total += 1
                bytes_checked += g.job_bytes
            tail = payload[block.jobs*g.job_bytes:]
            if any(tail):
                raise ValueError("uninitialized physical superblock tail")
            bytes_checked += len(tail)
            file_pos += block.bytes
        if file.read(1) or total != g.jobs or digest.hexdigest() != index["native_sha256"]:
            raise ValueError("superblock content/index mismatch")
    print(json.dumps(dict(tensor=tensor,format=g.fmt,tc_jobs=total,bytes_compared=bytes_checked,
                          physical_size=file_pos,sha256=digest.hexdigest())))


def ledger(model_root, c28, output):
    baseline = json.loads(c28.read_text())
    rows = []
    for p in baseline["plans"]:
        fmt = {"W4+zp":1,"MXFP4":2}[p["format"]]
        ctx = next(c for c in p["contexts"] if c["context"] == 128)
        meta = json.loads((model_root/p["model"]/f"f{fmt}.json").read_text())
        tensors = {k:Geometry(r["rows"],r["columns"],r["group"],fmt) for k,r in
                   meta["matrices"].items() if not k.startswith("mtp.")}
        for size in (32768,65536):
            baseline_queues = ctx["programs"]["K0"]["queues"]
            old_total = baseline_queues["LD0"] + baseline_queues["LD1"]
            old_proj = sum(t.jobs for t in tensors.values())
            old_dn = 18*STATE_ROWS
            fixed = old_total - old_proj - old_dn
            if fixed < 0:
                raise ValueError("C28 ledger undercounts projection and state")
            new_proj = sum(ceildiv(g.jobs,size//g.job_bytes) for g in tensors.values())
            new_dn = 18*ceildiv(STATE_ROWS,64)
            total = new_proj + new_dn + fixed
            qkv = tensors[QKV]
            qkv_ld = ceildiv(qkv.jobs,size//qkv.job_bytes)
            rows.append(dict(model=p["model"],format=p["format"],block_bytes=size,
                             old_LD=old_total,new_LD=total,ld_drop_pct=100*(1-total/old_total),
                             old_projection_LD=old_proj,new_projection_LD=new_proj,
                             other_LD=fixed,old_DN_LD_or_ST=old_dn,new_DN_LD_or_ST=new_dn,
                             native_weight_ddr_bytes=new_proj*size,compact_weight_bytes=sum(
                                 g.compact_input_bytes for g in tensors.values()),
                             qkv_old_LD=qkv.jobs,qkv_new_LD=qkv_ld,
                             qkv_tc_jobs=qkv.jobs,qkv_LD_drop_pct=100*(1-qkv_ld/qkv.jobs),
                             qkv_weight_ddr_bytes=qkv_ld*size,qkv_compact_bytes=qkv.compact_input_bytes,
                             qkv_LD_plus_TC=qkv.jobs+qkv_ld))
    output.mkdir(parents=True,exist_ok=True)
    with (output/"ld-ledger.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output/"ld-ledger.json").write_text(json.dumps(rows,indent=2)+"\n")
    base = 0x800000000
    ds = state_batches(base,0,0x100000,64)
    state = [dict(asdict(r),load_desc=hex(r.load_desc),store_desc=hex(r.store_desc)) for r in ds]
    state_layout = dict(row_bytes=STATE_ROW_BYTES,batch_rows=64,batch_bytes=32768,
                        logical_state_rows=STATE_ROWS,logical_state_bytes=STATE_ROWS*STATE_ROW_BYTES,
                        ddr_base=hex(base),example_committed_offset=0,example_shadow_offset=0x100000,
                        stage_order=["LD committed", "process rows and flush shadow SRAM", "ST shadow", "final AXI B", "release slot"],
                        batches=state)
    (output/"state-layout.json").write_text(json.dumps(state_layout,indent=2)+"\n")


def summarize(output):
    names = ("read-solo","read-dual","write","write-credit-gap")
    fuzz = (output/"v2-rtl.log").read_text()
    passes = re.findall(r"C28_TMA_FUZZ_PASS version=2 seed=(\d+) bytes=57344",fuzz)
    if sorted(map(int,passes)) != list(range(48)):
        raise ValueError("expected all C27 seeds, once per seed")
    for log, tag in (("v2-negative.log","C28_FROZEN_NEGATIVE_PASS"),
                     ("v2-epoch.log","C28_FROZEN_EPOCH_PASS")):
        if tag not in (output/log).read_text():
            raise ValueError(f"missing regression evidence in {log}")
    rows = []
    for kib in (32,64):
        for name in names:
            text = (output/f"{kib}-kib-{name}.log").read_text()
            rec = next(x for x in text.splitlines() if x.startswith("C28_TMA_BENCH "))
            counters = {k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",rec)}
            if counters["version"] != 2 or counters["rtt"] != 80 or counters["bytes"] != 1024*kib:
                raise ValueError("unexpected benchmark")
            rows.append(dict(test=name,kib=kib,clock_mhz=200,rtt_ns=400,**counters,
                             end_to_end_gbs=counters["bytes"]*0.2/counters["cycles"],
                             active_gbs=counters["bytes"]*0.2/counters["active"]))
    with (output/"bandwidth.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    gate = {r["test"]:r["end_to_end_gbs"]>=9.5 for r in rows if r["kib"]==32}
    metric = dict(fuzz_cases=48,fuzz_checked_bytes=48*57344,mpu_epoch_pass=True,bandwidth=rows,
                  gate_32_kib_dual_read=gate["read-dual"],gate_32_kib_write=gate["write"],
                  scope="standalone Wave4D v2 plus frozen VQ; credit-gap is a sensitivity, not integrated Bond")
    (output/"tma-metrics.json").write_text(json.dumps(metric,indent=2)+"\n")
    print(json.dumps(metric))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_subparsers(dest="mode",required=True)
    emit = mode.add_parser("emit")
    emit.add_argument("image",type=Path)
    emit.add_argument("metadata",type=Path)
    emit.add_argument("output",type=Path)
    emit.add_argument("--tensor",default=QKV)
    emit.add_argument("--kib",type=int,choices=(32,64),default=64)
    emit.add_argument("--ddr-base",type=lambda x:int(x,0),default=0x800000000)
    emit.add_argument("--ddr-offset",type=lambda x:int(x,0),default=0)
    checked = mode.add_parser("verify")
    checked.add_argument("image",type=Path)
    checked.add_argument("metadata",type=Path)
    checked.add_argument("output",type=Path)
    stat = mode.add_parser("ledger")
    stat.add_argument("models",type=Path)
    stat.add_argument("c28",type=Path)
    stat.add_argument("output",type=Path)
    logs = mode.add_parser("summarize")
    logs.add_argument("output",type=Path)
    a = p.parse_args()
    if a.mode == "emit":
        emit_projection(a)
    elif a.mode == "verify":
        verify_projection(a.image,a.metadata,a.output)
    elif a.mode == "ledger":
        ledger(a.models,a.c28,a.output)
    else:
        summarize(a.output)


if __name__=="__main__":
    main()
