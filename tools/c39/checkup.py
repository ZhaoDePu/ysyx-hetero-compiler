"""Audit the signed P3-M4 replay against archived C37/C38 and Wave2."""
import argparse
from collections import Counter
import json
from pathlib import Path
import struct

from tools.c38.checkup import profile
from tools.c38.schedule import labels

CLOCKS = (150e6, 166.7e6, 200e6, 501e6, 705e6)
PROBE_NAMES = {256: "DeltaNet recurrence", 122: "DeltaNet gather", 772: "Head Top-1 window"}


def json_file(path):
    return json.loads(path.read_bytes())


def events(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def commit(path, token):
    records = events(path)
    r = records[-1]
    checked_layers = [v["layer"] for v in records if v["event"]=="layer_hidden_exact"]
    if (r["event"]!="commit" or r["token"]!=token or r["ddr_diff_bytes"] or r["sc_cycles"]
            or r["starts"]!=1 or r["last_b"]>=r["cycles"] or checked_layers!=list(range(24))):
        raise ValueError("full model gate failed: "+str(path))
    return {**r, "tok_s": {f"{hz/1e6:g}_MHz":hz/r["cycles"] for hz in CLOCKS}}


def micro(path, image, *, names=PROBE_NAMES):
    records = events(path)
    data = image.read_bytes()
    report = {}
    for tag,name in names.items():
        jobs = sum(q[2] for r in records if r["event"]=="profile" for q in r["vc"] if q[0]==tag)
        wall = sum(q[1] for r in records if r["event"]=="profile" for q in r["vc"] if q[0]==tag)
        if not jobs:
            continue
        classes = Counter()
        wait = memory = fetch = 0
        for r in records:
            if r.get("entry")!=tag:
                continue
            inactive, instruction_fetch, decode, issue, retire, capture, *unknown = r["states"]
            classes["adapter"] += inactive
            if any(unknown):
                raise ValueError("undocumented VC state")
            if not sum(r["states"][1:]):
                continue
            word = struct.unpack_from("<I",data,((tag//512)*512+r["pc"])*4)[0]
            op = word >> 28
            regs = (word>>12)&0xffff
            opfn = word>>8 & 15
            # Both chunk accumulators execute ADD dst,dst,s4,s0.
            if op==3 and opfn==0 and regs in (0xbbc8,0xddc8):
                key="ordered_scalar_dot_add"
            elif op==3:
                key="other_arithmetic"
            elif op in (1,2):
                key="load_store"
            elif op in (7,8):
                key="vc_row_cache"
            else:
                key="microcode_control"
            classes[key]+=instruction_fetch+decode+issue+retire+capture
            wait+=retire
            memory+=r["mem_stall"]
            fetch+=instruction_fetch+capture
        if sum(classes.values())!=wall:
            raise ValueError(f"{name} cycle classification differs from issue/complete ledger")
        report[name]=dict(wall=wall,jobs=jobs,classes=dict(classes),
                          arithmetic_retirement_wait=wait,sram_backpressure=memory,
                          microcode_fetch=fetch,**({"rows":jobs*128,
                          "cycles_per_row":wall/(jobs*128)} if tag in (89,256,320) else {}))
    return report


def code_size(path):
    data=path.read_bytes()
    chunks=struct.unpack("<1024I",data)
    pages=[4*(max(i for i in range(512) if chunks[i+512*p])+2) for p in (0,1)]
    payload=sum(size for words,size in labels(data).values() if words[0])
    return pages,payload


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("old",type=Path)
    p.add_argument("new",type=Path)
    args=p.parse_args()
    old,new,base=args.old,args.new,args.base
    full={}
    for model,sub,token,baseline in [("0.8B","08b",198,"dynamic-full-0.8b-rtl.jsonl"),
                                    ("2B","2b",8678,"full-2b-rtl.jsonl")]:
        c37=commit(base/baseline,token)
        c38=commit(old/f"full-{model}.jsonl",token)
        c39=commit(new/f"final-m4-{model}.jsonl",token)
        full[model]={"C37 (P3-M2)":c37,"C38 (P3-M2)":c38,"C39 strict (P3-M4)":c39}
        stem=f"c38-m4-full-{model}"
        if (new/(stem+".jsonl")).exists():
            same=commit(new/(stem+".jsonl"),token)
            same["profile"]=profile(new,stem+".jsonl",same)
            same["micro"]=micro(new/(stem+".jsonl"),old/f"ticket-{sub}/vc.bin")
            full[model]["C38 (P3-M4)"]=same
        c39["profile"]=profile(new,f"final-m4-{model}.jsonl",c39)
        folder=new/f"final-{sub}"
        c39["micro"]=micro(new/f"final-m4-{model}.jsonl",folder/"vc.bin")
        c39["tcm"]=json_file(folder/"tcm.json")["required_bytes"]
        c39["vc_pages_used"],c39["vc_payload_bytes"]=code_size(folder/"vc.bin")
        c39["pool_bytes"]=json_file(folder/"case.json")["pool_bytes"]
        if (c39["tcm"]>16384 or max(c39["vc_pages_used"])>2048
                or model=="0.8B" and c39["pool_bytes"]>512*1024**2
                or c39["verified_bytes"]!=c38["verified_bytes"]):
            raise ValueError("resource or coverage gate differs")
        for release,root,path in [
                (c37,base,"ctx-08b-start" if sub=="08b" else "ctx-2b-start"),
                (c38,old,f"ticket-{sub}")]:
            release["vc_pages_used"],release["vc_payload_bytes"]=code_size(root/path/"vc.bin")
            release["tcm"]=json_file(root/path/"tcm.json")["required_bytes"]
        if "C38 (P3-M4)" in full[model]:
            full[model]["C38 (P3-M4)"].update(
                {k:c38[k] for k in ("tcm","vc_pages_used","vc_payload_bytes")})
        if model=="2B":
            c37["idle_lower_bound"] = c37["cycles"] - sum(
                c37[k] for k in ("tc_busy","vc_busy","tma_busy"))
            isa=events(old/"baseline-2b-isa.jsonl")[0]
            c37["isa_pushes"] = sum(isa[k] for k in ("ld0","ld1","st","tc","vc"))
    l0={
        "C38":micro(new/"c38-m4-l0.jsonl",old/"ticket-08b/vc.bin"),
        "C39":micro(new/"final-m4-l0.jsonl",new/"final-08b/vc.bin")
    }
    dn=l0["C38"]["DeltaNet recurrence"]
    scalar=dn["classes"]["ordered_scalar_dot_add"]/dn["wall"]
    out=dict(rtl="801601e0c73bb43a68e8fa36e8a6ccbc122824eb",
             fixture="frozen P3-M4 Tile with C37 synthetic DDR fixture, RTT 80 cycles",
             full=full,l0_micro=l0,simd16=dict(started=False,trigger=False,
                          ordered_dot_add_fraction=scalar),
             rates_are_frequency_scaling=True)
    if scalar>=0.5:
        raise ValueError("resolve the SIMD threshold before releasing")
    print(json.dumps(out,indent=2))


if __name__ == "__main__":
    main()
