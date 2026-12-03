"""Build a draft-only compact head by gathering native quantized rows unchanged."""
import argparse
from collections import Counter
import csv
import ctypes as ct
import hashlib
import json
import mmap
from pathlib import Path
import numpy as np


from tools.c11_qwen_export import sha256
from tools.c23_qwen15b import CALIBRATION
from tools.c26.evaluate import pick, prefill, exact_state
from tools.c26.reference import Model, Weight, PREFIX


def select(tokens, vocab, count, exclude):
    frequency=Counter(tokens)
    candidates=sorted(range(vocab),key=lambda n:(-frequency[n],n))
    ranked=[i for i in candidates if i not in exclude][:count]
    if len(ranked)!=count:
        raise ValueError("not enough vocabulary entries")
    return sorted(ranked)


def shortlist(tokenizer):
    # The independent C23 calibration prompts and a fixed source-code corpus
    # contribute counts. Unseen tokens fall back to the official BPE ID rank.
    probes=list(CALIBRATION)
    for name in ("tools/c26/reference.py","tools/c26/ledger.py","runtime/p22_contract/p22_vc.c"):
        probes.append(Path(name).read_text())
    ids=[i for s in probes for i in tokenizer.encode(s,add_special_tokens=False).ids]
    vocab=tokenizer.get_vocab_size()
    excluded={i for i,token in tokenizer.get_added_tokens_decoder().items() if token.special}
    # get_added_tokens_decoder maps global numeric IDs to AddedToken.
    chosen=select(ids,vocab,32768,excluded)
    return chosen,dict(samples=len(probes),training_tokens=len(ids),unique_tokens=len(set(ids)),
                       corpus_sha256=hashlib.sha256("\n".join(probes).encode()).hexdigest(),
                       rank_backstop="official token ID",excluded_specials=len(excluded))


def build(weight,indices,path):
    key=PREFIX+"embed_tokens.weight"
    meta=weight.meta["matrices"][key]
    n=len(indices)
    rows,g,h=meta["rows"],meta["group"],meta["columns"]
    groups=h//g
    layout=[]
    with path.open("wb") as f:
        for name,size in (("packed",g//2),("scale",2 if weight.meta["format"]==1 else 1),("zero",1)):
            off=meta[name]
            if off is None:
                layout.append(None)
                continue
            input=np.ndarray((groups,rows,size),"u1",weight.mem,off)
            layout.append(f.tell())
            for group in range(groups):
                f.write(input[group,indices].tobytes())
    return layout


class Head:
    def __init__(self,weight,path,indices,layout):
        self.ids=np.asarray(indices,dtype=np.int32)
        with path.open("rb") as f:
            self.mem=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_COPY)
        address=ct.addressof(ct.c_char.from_buffer(self.mem))
        self.args=[address+x if x is not None else None for x in layout]
        self.args += [len(indices),weight.config["hidden_size"],weight.meta["format"],weight.meta["group"]]
        self.project=weight.lib.c26_project

    def scores(self,x):
        x=np.ascontiguousarray(x,dtype=np.float32)
        y=np.empty(len(self.ids),dtype=np.float32)
        self.project(*self.args,x.ctypes.data,y.ctypes.data)
        return y


def experiment(model,head,ids,n,k,stops):
    target,draft,h,logits=prefill(model,ids,True)
    tokens,accepted,full_hits,target_hits,verified=[],[],0,0,0
    shortlist_ids=set(map(int,head.ids))
    for _ in range(n):
        target_start,draft_start=target.snapshot(),draft.snapshot()
        inputs=[pick(logits,stops,False)]
        dh=h
        for _ in range(k):
            dh,_=model.draft(inputs[-1],dh,draft,False)
            local=head.scores(dh)
            full=model.lin(PREFIX+"embed_tokens",dh)
            if not np.array_equal(local,full[head.ids]):
                raise ValueError("packed gather changed a draft row")
            full_hits+=pick(full,stops,False) in shortlist_ids
            inputs.append(int(head.ids[local.argmax()]))
        trial=[model.step(t,target) for t in inputs]
        for _,scores in trial:
            target_hits+=pick(scores,stops,False) in shortlist_ids
            verified+=1
        j=0
        for (_,scores),proposal in zip(trial,inputs[1:]):
            if pick(scores,stops,False)!=proposal:
                break
            j+=1
        if j<k:
            target.restore(target_start)
            commit=[model.step(t,target) for t in inputs[:j+1]]
            if any(not np.array_equal(a[1],b[1]) for a,b in zip(commit,trial)):
                raise ValueError("post-restore target logits drift")
        else:
            commit=trial
        draft.restore(draft_start)
        for token,(newh,_) in zip(inputs,commit):
            model.draft(token,h,draft,False)
            h=newh
        logits=commit[-1][1]
        accepted.append(j)
        tokens.extend(inputs[:j+1])
    serial,_,_,gold=prefill(model,ids)
    for t in tokens:
        if t!=pick(gold,stops,False):
            raise ValueError("shortlist changed greedy target output")
        _,gold=model.step(t,serial)
    if not exact_state(serial,target):
        raise ValueError("shortlist changed committed target state")
    return dict(matched=len(tokens),rounds=n,tau=len(tokens)/n,full_head_hit=full_hits,
                draft_proposals=n*k,target_head_hit=target_hits,verified_positions=verified,
                rejected=sum(j<k for j in accepted),replay_tokens=sum(j+1 for j in accepted if j<k),
                prefixes=accepted,tokens=tokens)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("source","pack","library","prompts","out"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--rounds",type=int,default=3)
    a=p.parse_args()
    from tokenizers import Tokenizer
    a.out.mkdir(parents=True,exist_ok=True)
    tok=Tokenizer.from_file(str(a.source/"tokenizer.json"))
    idx,policy=shortlist(tok)
    weight=Weight(a.source,a.pack,a.library)
    packed=a.out/"head32k.bin"
    layout=build(weight,idx,packed)
    (a.out/"shortlist.json").write_text(json.dumps(dict(ids=idx,offsets=layout,bytes=packed.stat().st_size,
             sha256=sha256(packed),source_sha=weight.meta["sha256"],policy=policy),separators=(",",":"))+"\n")
    head=Head(weight,packed,idx,layout)
    model=Model(weight)
    prompts=json.loads(a.prompts.read_text())
    eos=tuple(tok.token_to_id(t) for t in ("<|endoftext|>","<|im_end|>"))
    rows=[]
    for source in prompts:
        name=source["name"]
        if name not in ("p1","p2","fib"):
            continue
        ids=tok.encode(f'<|im_start|>user\n{source["prompt"]}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
                       add_special_tokens=False).ids
        for k in range(1,5):
            r=experiment(model,head,ids,a.rounds,k,eos)
            (a.out/f"{name}-k{k}.json").write_text(json.dumps(r,separators=(",",":"))+"\n")
            row=dict(prompt=name,k=k,**{b:c for b,c in r.items() if not isinstance(c,list)})
            rows.append(row)
            with (a.out/"experiments.csv").open("w",newline="") as f:
                cw=csv.DictWriter(f,list(row))
                cw.writeheader()
                cw.writerows(rows)
            print(row,flush=True)


if __name__=="__main__":
    main()
