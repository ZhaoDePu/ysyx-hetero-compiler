"""Exact greedy prefix transaction replay with two real Gen2 weight packs."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import numpy as np

from tools.c23_qwen15b_eval import Integer
from tools.c24.speculate import replay, pick
from tools.c24.attention import table
from tools.c23_qwen15b import V


class PackedDraft(Integer):
    def __init__(self, lib, weight):
        super().__init__(lib,weight)
        self.reset=self.lib.q15_reset
        self.rewind=self.lib.q15_rewind
        self.rewind.argtypes=[ct.c_void_p,ct.c_uint]
        self.rewind.restype=ct.c_int

    def logits(self, token):
        self.step(token,True)
        return self.score.copy()


def native(model,ids,length):
    model.lib.q15_reset(model.state)
    for tok in ids[:-1]: model.step(tok,False)
    tok=ids[-1]
    out=[]
    for _ in range(length):
        model.step(tok,True)
        tok=pick(model.score,V)
        out.append(tok)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("draft-lib","draft","target-lib","target","prompts","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--rounds",type=int,default=12)
    a=p.parse_args()
    prompts={x["name"]:x["ids"] for x in json.loads(a.prompts.read_text())}
    draft=PackedDraft(a.draft_lib,a.draft)
    target=Integer(a.target_lib,a.target)
    rows=[]
    details={}
    for name in ("p1","fib","p2"):
        ids=prompts[name]
        chosen,counts,elapsed=replay(draft,target,ids,"greedy",4,V,a.rounds,np.random.default_rng(25))
        expected=native(target,ids,len(chosen))
        if chosen!=expected:
            raise ValueError(f"exact greedy check failed: {name}")
        issued_draft_steps=3*len(counts)+counts.count(3)
        dbytes=issued_draft_steps*a.draft.stat().st_size
        tbytes=len(counts)*a.target.stat().st_size
        rows.append(dict(prompt=name,rounds=len(counts),matched=len(chosen),draft_accepted=sum(counts),delivered=len(chosen),
                         tau=len(chosen)/len(counts),draft_steps=issued_draft_steps,
                         draft_weight_bytes=dbytes,ideal_batched_target_weight_bytes=tbytes,
                         draft_mover_share_pct=100*dbytes/(tbytes+dbytes),cpu_replay_seconds=sum(elapsed)))
        details[name]=dict(prefix_counts=counts,generated=chosen,baseline=expected)
        print(rows[-1],flush=True)
    table(a.out,rows)
    a.out.with_suffix(".json").write_text(json.dumps(details,indent=2)+"\n")
    draft.lib.q15_close(draft.state)
    target.lib.q15_close(target.state)

if __name__=="__main__":
    main()
