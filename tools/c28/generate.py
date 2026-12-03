"""Emit the inputs, firmware and golden results for the single-Tile ladder."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess

from firmware.gen2_npc.build import link_text
from tools.c27.waits import Access
from tools.c28.plan import BEAT, DDR_BYTES, DEFAULT_DDR, IMAGE, Layout, Plan, write_image


def sha(data):
    return hashlib.sha256(data).hexdigest()


def hex_rows(out,locations):
    with out.open("w",encoding="ascii") as f:
        rows=sorted(locations)
        if not rows:
            rows=[(0,bytes(BEAT))]
        for addr,blob in rows:
            f.write(f"@{addr//BEAT:x} {blob[::-1].hex()}\n")


def nonzero_ddr(data):
    for i in range(0,len(data),BEAT):
        row=data[i:i+BEAT]
        if any(row):
            yield i,row


def parse_lines(items):
    result={}
    for addr,hexdata in items:
        data=bytes.fromhex(hexdata)
        if addr in result or addr%BEAT or len(data)!=BEAT:
            raise ValueError("duplicate or invalid fixture line")
        result[addr]=data
    return result


def coalesce(lines,layout):
    start=0
    data=bytearray()
    region=None
    for addr,chunk in sorted(lines.items()):
        owner=layout.owner(addr,BEAT)
        if addr!=start+len(data) or owner!=region:
            if data:
                yield start,bytes(data)
            start=addr
            data.clear()
            region=owner
        data.extend(chunk)
    if data:
        yield start,bytes(data)


def emit_case(out,code,words,plan,init,expected,sram,outputs,provenance):
    out.mkdir()
    image,queues=plan.emit(code)
    write_image(out,image)
    ucode=b"".join(struct.pack("<I",v) for v in words)
    if not words or len(ucode)>2048:
        raise ValueError("microcode RAM overflow")
    (out/"vc.bin").write_bytes(ucode)
    (out/"vc.hex").write_text("".join(f"{v:08x}\n" for v in words))
    hex_rows(out/"ddr_init.hex",nonzero_ddr(init))
    hex_rows(out/"ddr_final.hex",nonzero_ddr(expected))
    at_start={i:image[i:i+BEAT] for i in range(0,len(image),BEAT)}
    hex_rows(out/"sram_final.hex",{**at_start,**sram}.items())
    read_lines=sum(a.size for c in plan.commands if c.queue in (0,1)
                   for a in c.accesses if a.space=="ddr")//BEAT
    write_lines=sum(x["bytes"] for x in outputs)//BEAT
    (out/"dims.txt").write_text(f"{len(image)//BEAT} {len(words)} {read_lines} {write_lines}\n")
    payload=bytearray()
    ddr_writes=[]
    for offset,data in nonzero_ddr(init):
        ddr_writes.append({"offset":offset,"payload_offset":len(payload),"bytes":len(data)})
        payload.extend(data)
    (out/"ddr_input.bin").write_bytes(payload)
    golden=b"".join(expected[x["offset"]:x["offset"]+x["bytes"]] for x in outputs)
    (out/"ddr_golden.bin").write_bytes(golden)
    for row in outputs:
        off,n=row["offset"],row["bytes"]
        row["sha256"]=sha(expected[off:off+n])
    manifest={
        "name":out.name,"ddr_base":f"0x{plan.base:x}","ddr_aperture_bytes":len(init),
        "ddr_init_policy":"zero test aperture before applying sparse rows",
        "ddr_writes":ddr_writes,"ddr_outputs":outputs,"ddr_final_sha256":sha(expected),
        "ddr_golden_sha256":sha(golden),"ddr_input_sha256":sha(payload),
        "npc_sha256":sha(image),"vc_sha256":sha(ucode),"npc_tcm_bytes":len(image),
        "npc_tcm_limit":IMAGE,"npc_records":(len(image)-1152)//64,
        "bank_use_b":[v+(len(image) if g==0 else 0) for g,v in enumerate(plan.coverage())],"queues":queues,"jobs":plan.describe(),"provenance":provenance,
    }
    (out/"case.json").write_text(json.dumps(manifest,indent=2)+"\n")


def basic(code,words,layout,out,golden):
    d=bytes(DDR_BYTES)
    emit_case(out/"step1-mmio-start-irq",code,words,Plan(layout,DEFAULT_DDR),d,d,{},[],
              {"reference":"NPC TLV read, MMIO FENCE write/read, IRQ and unchanged DDR"})
    initial=subprocess.check_output([str(golden),"input"])
    expected=subprocess.check_output([str(golden),"expected"])
    plan=Plan(layout,DEFAULT_DDR)
    n=64*1024
    addr=layout.claim("active",0,n)
    plan.tma("ddr_read_64k",0,0,addr,n)
    plan.tma("ddr_write_64k",2,2*n,addr,n)
    sram={addr+i:initial[i:i+BEAT] for i in range(0,n,BEAT)}
    emit_case(out/"step2-64k-roundtrip",code,words,plan,initial,expected,sram,
              [{"offset":2*n,"bytes":n,"sram_start":addr}],{"reference":"strict C99 golden.c"})


def engine_case(case,code,default,layout,out):
    name=case["name"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]+",name):
        raise ValueError("portable case name required")
    words=[int(x,16) if isinstance(x,str) else x for x in case.get("ucode",[])] or default
    loads,results=(parse_lines(case[k]) for k in ("sram_init","sram_expected"))
    plan=Plan(layout,DEFAULT_DDR)
    init=bytearray(DDR_BYTES)
    cursor=0
    for i,(addr,data) in enumerate(coalesce(loads,layout)):
        init[cursor:cursor+len(data)]=data
        plan.tma(f"input_{i:03d}",i%2,cursor,addr,len(data))
        cursor+=len(data)
    for job in case["jobs"]:
        plan.add(job["name"],job["queue"],int(job["descriptor"],0),
                 tuple(Access(**x) for x in job.get("accesses",[])),job.get("after",[]))
    expected=bytearray(init)
    outputs=[]
    cursor=max(cursor,DDR_BYTES//2)
    for i,(addr,data) in enumerate(coalesce(results,layout)):
        expected[cursor:cursor+len(data)]=data
        plan.tma(f"output_{i:03d}",2,cursor,addr,len(data))
        outputs.append({"offset":cursor,"bytes":len(data),"sram_start":addr})
        cursor+=len(data)
    emit_case(out/name,code,words,plan,init,expected,{**loads,**results},outputs,
              {"step":case["step"],"source":case.get("provenance",{})})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("handoff",type=Path)
    p.add_argument("npc_object",type=Path)
    p.add_argument("golden",type=Path)
    p.add_argument("--engine-cases",type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True)
    layout=Layout.load()
    count=layout.verify_markdown(Path("tools/c26/MAPPING.md"))
    (a.out/"sram-layout.json").write_text(json.dumps({"regions":[asdict(r) for r in layout.regions.values()],
               "matches_c26_intervals":count,"tcm_records":238},indent=2)+"\n")
    code=link_text(a.npc_object)
    default=[int(v,16) for v in (a.handoff/"microcode/vc_ucode.hex").read_text().split()]
    if not (a.out/"step1-mmio-start-irq").exists():
        basic(code,default,layout,a.out,a.golden)
    if a.engine_cases:
        cases=json.loads(a.engine_cases.read_text())
        for case in cases:
            if not (a.out/case["name"]).exists():
                engine_case(case,code,default,layout,a.out)


if __name__=="__main__":
    main()
