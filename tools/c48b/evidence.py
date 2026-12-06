"""Validate real-weight witnesses and emit transactions for the C99 simulator."""
import argparse
import ast
import csv
import json
from pathlib import Path

CASES = ([], [4,3,2,1], [1,2,3], [3,-1,3,0,-10])


def bubble(text):
    fence = chr(96)*3
    tree = ast.parse(text.removeprefix(fence+"python\n").removesuffix(fence).strip())
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef):
        raise ValueError("expected one complete function")
    valid = (ast.Module,ast.FunctionDef,ast.arguments,ast.arg,ast.Assign,ast.For,
             ast.If,ast.Return,ast.Call,ast.Name,ast.Load,ast.Store,ast.Tuple,
             ast.Constant,ast.Subscript,ast.Compare,ast.Gt,ast.BinOp,ast.Add,ast.Sub)
    for node in ast.walk(tree):
        if not isinstance(node,valid) or (isinstance(node,ast.Call) and
           (not isinstance(node.func,ast.Name) or node.func.id not in ("range","len"))):
            raise ValueError("unexpected generated code")
    funcs={}
    exec(compile(tree,"<captured-bubble-sort>","exec"),{"__builtins__":{"len":len,"range":range}},funcs)
    return sum(funcs["bubble_sort"](list(a))==sorted(a) for a in CASES)


def inspect(source, rows):
    scenarios = json.loads(source.read_text())
    records=[]
    for label, turns in scenarios.items():
        tokens=trials=selected_1=selected_2=singles=checked_logits=0
        for turn in turns:
            seen=[]
            for job in turn["rounds"]:
                i = job["pos"]-turn["start_pos"]
                p = job["prefix"]
                slot0,slot1 = job["slots"]
                assert job["seed"]==turn["input_ids"][i]
                seen.append(job["seed"])
                if p==2:
                    seen.append(job["draft"])
                accepted=job["slots"][:p]
                assert accepted==turn["baseline"][i:i+p]
                checked_logits+=len(accepted)
                if slot1 is None:
                    singles+=1
                    continue
                records.append((job["pos"],job["seed"],job["draft"],slot0["token"],slot1["token"],p))
                trials+=1
                selected_1+=p==1
                selected_2+=p==2
            assert seen==turn["input_ids"]
            tokens+=len(seen)
        rows.append(dict(model=source.stem,scenario=label,tokens=tokens,
            committed_logit_and_state_hashes=checked_logits,verified_m2_starts=trials,
            selected_p1=selected_1,selected_p2=selected_2,ordinary_m1_starts=singles,
            tau=round((selected_1+2*selected_2)/trials,5) if trials else "",
            bubble_tests=bubble(turns[0]["text"]) if label=="bubble" else ""))
    source.with_suffix(".transactions.txt").write_text(
        "".join(" ".join(map(str,row))+"\n" for row in records))


def ledger(source, images):
    sizes = {x:(images/x).stat().st_size for x in ("draft.w4","draft.meta","global-id.u32")}
    legacy = json.loads(source.read_bytes())
    result=[]
    for row in legacy:
        ctx,cap=row["context"],row["capacity"]
        kv=(ctx*1088+4095)&~4095
        raw=[20201472,4096,sizes["draft.w4"],sizes["draft.meta"],
             (images/f"draft-ctx{ctx}.aux").stat().st_size,kv,kv]
        used=row["pool_bytes"]
        offsets=[]
        for n in raw:
            used=(used+4095)&~4095
            offsets.append({"offset":used,"bytes":n})
            used+=n
        assert used<=cap
        result.append(dict(context=ctx,capacity=cap,base_pool=row["pool_bytes"],region_order=(
           "p1_state","PFX1_page","draft_w4","draft_meta","draft_aux","draft_kv0","draft_kv1"),
           regions=offsets,pool_peak=used,pool_margin=cap-used,host_id_map=sizes["global-id.u32"]))
    (images/"pool-extension.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("bench","legacy","images","out"):
        p.add_argument("--"+x,type=Path,required=True)
    a=p.parse_args()
    rows=[]
    for m in ("0.8B","2B"):
        inspect(a.bench/(m+".json"),rows)
        ledger(a.legacy/m/"pool-layout.json",a.images/m)
    with a.out.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
