"""Read the frozen-tile cycle, instruction and reference ledgers."""
import argparse
from collections import Counter
import json
from pathlib import Path

from tools.c37.checkup import events, file, load_commit, rate
from tools.c38.account import groups
from tools.c38.schedule import CACHED_DN, PAIR_CAST, cached_recurrence

CLOCKS=(150_000_000,166_665_001,199_998_001,501_000_000,705_000_000)
NPC=("fetch_execute_or_internal_io", "control_tcm_port", "vq_fence_read",
     "result_read_or_ack", "vq_push", "other_control_mmio", "halted_or_idle")
VC={
    0:"RMSNorm",19:"SwiGLU",27:"Residual",34:"DeltaNet convolution",
    51:"DeltaNet gates",63:"DeltaNet gain select",70:"DeltaNet L2 norm",
    89:"DeltaNet recurrence",122:"DeltaNet gather",133:"DeltaNet gated norm",
    158:"I2F",CACHED_DN:"DeltaNet recurrence",PAIR_CAST:"I2F",
    512:"RoPE",527:"KV8 packing",660:"KV8 metadata",680:"KV8 unpack",
    711:"KV8 transpose",729:"GQA update",760:"GQA finish",
    772:"Head Top-1 window",804:"Head Top-1 merge",
    830:"Head Top-1 rank return",839:"Head token publication",1024:"QuantPack",
}


def profile(root,name,expected,*,extra_labels=None):
    vc_names=VC if extra_labels is None else {**VC,**extra_labels}
    rows=[r for r in events(root,name) if r["event"]=="profile"]
    if len(rows)!=25 or sum(r["wall"] for r in rows)!=expected["cycles"]:
        raise ValueError("incomplete per-stage cycle capture: "+name)
    cycles,jobs,idle_cpu,cpu=Counter(),Counter(),Counter(),Counter()
    tail=[]
    for r in rows:
        labels=Counter()
        for pc,n,k in r["vc"]:
            labels[vc_names[pc]]+=n
            jobs[vc_names[pc]]+=k
        cycles.update(labels)
        idle_cpu.update(dict(zip(NPC,r["idle_npc"],strict=True)))
        cpu.update(dict(zip(NPC,r["npc_port"],strict=True)))
        if sum(r["npc_port"])!=r["wall"] or sum(r["idle_npc"])!=r["idle"]:
            raise ValueError("cycle classes do not sum to stage WALL or idle")
        tail.append(dict(stage=r["stage"],vc_cycles=dict(labels),**{k:r[k] for k in
                         ("wall","tc","dma","idle","compute_dma","push","npc_port","idle_npc")}))
    if sum(cycles.values())!=expected["vc_busy"] or sum(r["idle"] for r in rows)!=expected["all_engines_idle"]:
        raise ValueError("engine time disagrees with full-token fixture counters")
    if sum(sum(r["push"]) for r in rows)!=expected["vq_pushes"]:
        raise ValueError("PUSH attribution disagrees with full-token ledger")
    return dict(stages=tail,vc_cycles=dict(cycles),vc_jobs=dict(jobs),
                npc_ports=dict(cpu),idle_npc_ports=dict(idle_cpu))


def symbols(path):
    result={}
    for line in path.read_text().splitlines():
        row=line.split()
        if len(row)==8 and row[3]=="NOTYPE" and row[6]=="2":
            result[row[7]]=int(row[1],16)
    return result


def instruction_profile(root,name,new):
    rows=events(root,name+"-isa.jsonl")
    if len(rows)!=2 or sum(v[1] for v in rows[1]["pc"])!=rows[0]["instructions"]:
        raise ValueError("missing RV32E instruction histogram")
    m=symbols(root/("ticket-isa-symbols.txt" if new else "baseline-isa-symbols.txt"))
    value=Counter()
    for pc,count in rows[1]["pc"]:
        if pc<m["value"]:
            name="recipe and loop"
        elif pc<m["push"]:
            name="dictionary decode"
        elif pc<m["ack"]:
            name="generic VQ submit"
        elif pc<m["relocate"]:
            name="result mailbox"
        elif not new or pc<m["hot_run"]:
            name="DDR relocation"
        else:
            name="TC and paired DMA fast path"
        value[name]+=count
    return dict(totals=rows[0],by_pc_range=dict(value),stage_instructions=rows[1]["stage"])


def case(root,name,stage,token):
    rows=events(root,name)
    hit=load_commit(root,name,stage)
    if not hit or hit["token"]!=token:
        raise ValueError("missing/exact-token failure: "+name)
    if stage=="commit" and [r["layer"] for r in rows
                            if r["event"]=="layer_hidden_exact"]!=list(range(24)):
        raise ValueError("incomplete layer closure: "+name)
    return hit


def reference(root,c37,model):
    old=file(c37,"behavior-"+model+".json")
    new=file(root,"ticket-behavior-"+model+".json")
    fields=("position","input","token","hidden_sha256","logits_sha256","layers","state","starts")
    for before,after in zip(old["steps"],new["steps"],strict=True):
        if any(before[k]!=after[k] for k in fields):
            raise ValueError("expected exact C37 continuation: "+model)
    if "mtp" in old and old["mtp"]!=new["mtp"]:
        raise ValueError("MTP prefix differs: "+model)
    return dict(positions=len(new["steps"]),tokens=[r["token"] for r in new["steps"]],
                scope=new["scope"],mtp=new.get("mtp"),fib=new.get("fib_tests"))


def collect(root,c37):
    entries={}
    for model,token,suffix,oldtrace,oldcase in (
        ("0.8B",198,"08b","dynamic-full-0.8b-rtl.jsonl","ctx-08b-start"),
        ("2B",8678,"2b","full-2b-rtl.jsonl","ctx-2b-start")):
        old=case(c37,oldtrace,"commit",token)
        new=case(root,f"full-{model}.jsonl","commit",token)
        before=file(c37,f"{oldcase}/tcm.json")["required_bytes"]
        after=file(root,f"ticket-{suffix}/tcm.json")["required_bytes"]
        if after>16384 or min(new["compute_dma_overlap"],new["tc_vc_overlap"])<=0:
            raise ValueError("TCM gate or engine overlap failed")
        if any(new[label]!=old[label] for label in ("ddr_read_bytes","ddr_write_bytes","tc_jobs","verified_bytes")):
            raise ValueError("C38 changed the checked workload or off-chip traffic")
        if new["mailbox"]!=new["tc_jobs"]+5:
            raise ValueError("publication did not account for all five VC mailboxes")
        old["tcm_bytes"],new["tcm_bytes"]=before,after
        old["vc_payload_bytes"]=1992
        new["vc_payload_bytes"]=1992+len(cached_recurrence())+32
        old["vc_upload_bytes"]=new["vc_upload_bytes"]=4096
        if model=="2B":
            transport=file(c37,"isa-single-v2-2b.json")
            old["vq_pushes"]=sum(transport[q] for q in ("ld0","ld1","st","tc","vc"))
            old["push_source"]="RV32E instruction replay of fixed baseline binary"
            old["all_engines_idle_lower_bound"]=old["cycles"]-sum(
                old[k] for k in ("tc_busy","vc_busy","tma_busy"))
        entries[model]=dict(c37=old,c38=new,
              speedup=old["cycles"]/new["cycles"],
              pool_bytes=file(root,f"ticket-{suffix}/case.json")["pool_bytes"],
              c37_clock_projection=[rate(old["cycles"],clock) for clock in CLOCKS],
              c38_clock_projection=[rate(new["cycles"],clock) for clock in CLOCKS],
              c38_profile=profile(root,f"full-{model}.jsonl",new),
              c38_instructions=instruction_profile(root,"ticket-"+suffix,True),
              c37_instructions=instruction_profile(root,"baseline-"+suffix,False),
              c37_push_by_operator=groups(c37/oldcase,VC),
              c38_push_by_operator=groups(root/f"ticket-{suffix}",VC),
              behavior=reference(root,c37,model))
        for key in ("c37","c38"):
            actual=entries[model][key]["vq_pushes"]
            if sum(entries[model][key+"_push_by_operator"]["total"].values())!=actual:
                raise ValueError("operator issue counts disagree with the checked trace")

    baseline_profile=case(root,"c37-baseline-profile.jsonl","commit",198)
    if baseline_profile["cycles"]!=entries["0.8B"]["c37"]["cycles"]:
        raise ValueError("instrumented benchmark changed the baseline cycle count")
    entries["0.8B"]["c37_profile"]=profile(root,"c37-baseline-profile.jsonl",baseline_profile)
    for value in entries.values():
        for key in ("c37","c38"):
            measured=value.get(key+"_profile")
            if not measured:
                continue
            counted=value[key+"_push_by_operator"]["stages"]
            if any(sum(static.values())!=sum(hw["push"]) for static,hw in
                   zip(counted,measured["stages"],strict=True)):
                raise ValueError("operator issue counts disagree with the measured stages")
    fib=reference(root,c37,"2B-fib")
    if len(fib["fib"])!=6 or any(r["actual"]!=r["expected"] for r in fib["fib"]):
        raise ValueError("2B Fibonacci gate failed")
    faults={}
    for name in ("B","NaN","late-B"):
        r=events(root,"fault-"+name+".jsonl")[-1]
        if r["event"]!="rejected" or not r["state_unchanged"]:
            raise ValueError("fault isolation failed: "+name)
        faults[name]=r
    return dict(schema="Valence Gen2 checkup-v3.1", rtl="P3-M2@f61951227127ae52cb784b47aceb3eef3c782efd",
                scope="Single token, ctx=1, frozen Tile AXI fixture. Frequencies only rescale measured cycles.",
                models=entries, fib=fib, native_ctx128_l3=case(root,"ctx128.jsonl","history_probe",198),
                faults=faults)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("c37",type=Path)
    a=p.parse_args()
    (a.root/"checkup-v3.1.json").write_text(json.dumps(collect(a.root,a.c37),indent=2)+"\n")
