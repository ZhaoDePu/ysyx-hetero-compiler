"""Native greedy and active verify/rewind for a real target+draft pair."""
import argparse
import json
from pathlib import Path

import numpy as np
from tools.c24.speculate import replay
from tools.c25.speculative import PackedDraft, native
from tools.c25b.evaluate import Reference
from tools.c23_qwen15b_eval import V


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("draft","draft-lib","target","target-lib","prompts","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--k",type=int,choices=(1,2,3,4),required=True)
    p.add_argument("--mode",type=int,choices=range(4),default=3)
    p.add_argument("--rounds",type=int,default=12)
    a=p.parse_args()
    ps={entry["name"]:entry["ids"] for entry in json.loads(a.prompts.read_text())}
    draft=PackedDraft(a.draft_lib,a.draft)
    target=Reference(a.target_lib,a.target,a.mode)
    results={}
    try:
        for name in ("p1","fib","p2"):
            ids=ps[name]
            trial,prefixes,_=replay(draft,target,ids,"greedy",a.k+1,V,a.rounds,np.random.default_rng(2516))
            truth=native(target,ids,len(trial))
            if trial!=truth:
                raise AssertionError(f"{name}: token drift under speculation")
            n=len(trial)
            results[name]=dict(matched=n,rounds=a.rounds,tau=n/a.rounds,
                               steps=a.rounds*a.k+prefixes.count(a.k),prefixes=prefixes,ids=trial)
            print(name,n,n/a.rounds,flush=True)
    finally:
        draft.lib.q15_close(draft.state)
        target.lib.q15_close(target.state)
    a.out.write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
