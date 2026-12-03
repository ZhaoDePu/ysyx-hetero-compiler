"""Bind three actual C29 weight blocks to a frozen C28 whole-Tile C99 fixture."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

from firmware.gen2_npc.build import link_text
from tools.c27.waits import Access
from tools.c28.generate import emit_case
from tools.c28.plan import DDR_BYTES, DEFAULT_DDR, Layout, Plan
from tools.c29.tma_blocks import BEAT, Block, Geometry, bind_activation_scales


def activation(group):
    """A fixed, nonzero INT8 vector in the F2/M1 A-panel wire layout."""
    return b"".join(bytes(((i+11*j)*37+109)&255 for i in range(8)).ljust(64,b"\0")
                    for j in range(group//8))


def tc_descriptor(g, addresses, a, result):
    fmt = {1:2,2:3}[g.fmt]
    scale_mode = {1:0,2:2}[g.fmt]
    exponent = (-2 if g.fmt==1 else -3)&255
    desc = (addresses["config"] | a<<22 | addresses["b0"]<<44 | addresses["b1"]<<66
            | result<<88 | 1<<110 | 1<<115 | (g.group.bit_length()-6)<<116
            | (fmt | fmt<<3)<<118 | (scale_mode | scale_mode<<2)<<124
            | scale_mode<<128 | exponent<<130)
    return desc,struct.pack("<7I",fmt,2,1,g.group,scale_mode,scale_mode,exponent)


def testcase(source,handoff,code,oracle,dest):
    index = json.loads((source/"blocks.json").read_text())
    g = Geometry(**index["geometry"])
    layout = Layout.load()
    plan = Plan(layout,DEFAULT_DDR)
    ddr = bytearray(DDR_BYTES)
    a = activation(g.group)
    sram = {}
    results = []
    words = [int(v,16) for v in (handoff/"microcode/vc_ucode.hex").read_text().split()]
    rows = [Block(**{k:int(v,16) if k=="descriptor" else v for k,v in
                     row.items() if k!="jobs_from_first"}) for row in index["blocks"][:3]]
    if len(rows)!=3 or rows[0].ddr_offset or rows[-1].ddr_offset+rows[-1].bytes>192*1024:
        raise ValueError("smoke requires three native blocks at the DDR aperture origin")
    for q in (0,1):
        a_sram = layout.region(f"a{q}").start
        a_ddr = 192*1024+q*len(a)
        ddr[a_ddr:a_ddr+len(a)] = a
        plan.tma(f"act{q}",q,a_ddr,a_sram,len(a))
        for offset in range(0,len(a),BEAT):
            sram[a_sram+offset] = a[offset:offset+BEAT]
    with (source/"native.bin").open("rb") as file, tempfile.TemporaryDirectory() as tmp:
        load_buf = {}
        for row in rows:
            pos = row.ddr_offset
            payload = bytearray(file.read(row.bytes))
            row_index = row.index
            addr = next(row.jobs_from(g))
            local_acts = layout.region(f"a{row.queue}").start
            result = layout.region("out0").start + row_index*192
            # In actual decode VC publishes this operand; the smoke uses a
            # known FP16 1.0 / E8M0 exponent 127 patch before the DDR transfer.
            scale = np.full((g.k_groups,1),0x3c00 if g.fmt==1 else 127,dtype=np.uint16)
            bind_activation_scales(payload,row,g,scale)
            load_buf[row_index] = (bytes(payload),row,addr,local_acts,result)
            ddr[pos:pos+row.bytes] = payload
        def put(row_index):
            payload,row,_,_,_ = load_buf[row_index]
            plan.tma(f"block{row_index}",row.queue,row.ddr_offset,row.local,len(payload))
            for offset in range(0,len(payload),BEAT):
                sram[row.local+offset] = payload[offset:offset+BEAT]

        put(0)
        put(1)
        for i in range(3):
            payload,row,addr,act_addr,result = load_buf[i]
            desc,header = tc_descriptor(g,addr,act_addr,result)
            accesses = tuple(Access("sram",start,n,w) for start,n,w in (
                (addr["config"],192,False),(act_addr,len(a),False),
                (addr["b0"],g.native_bytes,False),(addr["b1"],g.native_bytes,False),
                (result,192,True),
            ))
            plan.add(f"tc{i}",3,desc,accesses)
            if i==0:
                # Access-footprint dependency generation must gate this ping
                # reuse until TC0 consumes the Bank 1 block.
                put(2)
            inp,out = Path(tmp)/"wire.bin",Path(tmp)/"oracle.bin"
            inp.write_bytes(header+payload[:192]+a+payload[192:g.job_bytes])
            subprocess.run([str(oracle),str(inp),str(out)],check=True)
            expected = out.read_bytes()
            if len(expected)!=192:
                raise ValueError("M1 output must contain 32 s48")
            for offset in range(0,192,BEAT):
                sram[result+offset] = expected[offset:offset+BEAT]
            out_ddr = 224*1024+i*len(expected)
            plan.tma(f"out{i}",2,out_ddr,result,len(expected))
            results.append((out_ddr,result,expected))
    job2 = next(row for row in plan.describe() if row["name"]=="block2")
    if {"name":"tc0","type":"memory"} not in job2["predecessors"]:
        raise ValueError("same-bank TC reuse dependency disappeared")
    expect = bytearray(ddr)
    outputs = []
    for pos,result,expected in results:
        expect[pos:pos+len(expected)] = expected
        outputs.append(dict(offset=pos,bytes=len(expected),sram_start=result))
    dest.mkdir(exist_ok=True)
    emit_case(dest/("native-pingpong-w4" if g.fmt==1 else "native-pingpong-mx"),code,words,plan,
              ddr,expect,sram,outputs,
              dict(source=index["tensor"],pack_sha256=index["input_pack_sha256"],
                   native_sha256=index["native_sha256"],scope="three M1 TC jobs, three complete 64 KiB blocks",
                   activation="synthetic A, exact neutral scale",golden="C28 independent C99 TC oracle"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source","handoff","npc_obj","oracle","output"):
        p.add_argument(key,type=Path)
    a = p.parse_args()
    testcase(a.source,a.handoff,link_text(a.npc_obj),a.oracle,a.output)


if __name__ == "__main__":
    main()
