"""Measure real native-draft acceptance and isolate two-stage LM-head quality."""
import argparse
import json
from math import exp
from pathlib import Path

import numpy as np

from tools.c26.evaluate import pick,prefill,lse
from tools.c26.reference import PREFIX,State,Weight
from tools.c28.decode_gold import state_bytes
from tools.c32.eval import decode,EOS
from tools.c32.model import Wave2,AuditedDense
from tools.c36.speculation import fork
from tools.c42.tokenizer import Tokenizer


PROMPTS={
    "zh": ("为什么 FPGA 适合低延迟推理？", "FPGA 能用专用流水线并行处理数据，从而降低延迟。"),
    "code": ("Write a Python function to reverse a string.", "def reverse_string(s):\n    return s[::-1]\n"),
    "fib": ("用 Python 写 fib(n)，只用两个变量迭代。", "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n"),
}


def exact(x,y):
    return np.ascontiguousarray(x).tobytes()==np.ascontiguousarray(y).tobytes()


def greedy(model,state,first,count):
    cursor=fork(state)
    output=[]
    snapshots=[]
    for _ in range(count):
        token=pick(first,EOS,False)
        _,first=model.step(token,cursor)
        output.append(token)
        snapshots.append(state_bytes(cursor))
    return output,snapshots


def speculate(model,state,draft_state,hidden,score,rounds,k,baseline):
    state,draft=fork(state),fork(draft_state)
    generated=[];counts=[];proposal_trace=[]
    for _ in range(rounds):
        proposals=[pick(score,EOS,False)]
        dh=hidden; trial_draft=fork(draft)
        for _ in range(k):
            dh,res=model.draft(proposals[-1],dh,trial_draft)
            proposals.append(pick(res,EOS,False))
        trial=fork(state)
        outputs=[model.step(token,trial) for token in proposals]
        j=0
        for (_,logits),proposed in zip(outputs,proposals[1:]):
            if pick(logits,EOS,False)!=proposed:
                break
            j+=1
        keep=proposals[:j+1]
        if j==k:
            state=trial
        else:
            for i,token in enumerate(keep):
                result=model.step(token,state)
                if not all(exact(x,y) for x,y in zip(result,outputs[i])):
                    raise ValueError("DeltaNet replay changed confirmed prefix")
        for token,(next_h,_) in zip(keep,outputs):
            model.draft(token,hidden,draft,False)
            hidden=next_h
        score=outputs[j][1]
        generated.extend(keep);counts.append(j);proposal_trace.append(proposals)
        ids,states=baseline
        if generated!=ids[:len(generated)] or state_bytes(state)!=states[len(generated)-1]:
            raise ValueError("token or committed bytes changed vs M=1")
    return dict(rounds=rounds,k=k,accepted=sum(counts),accepted_per_round=sum(counts)/rounds,
                tau=len(generated)/rounds,exact_tokens=len(generated),total_tokens=len(generated),
                accepted_prefix=counts,generated_ids=generated,proposed_ids=proposal_trace,
                committed_state_exact=True)


def cosine(x,y):
    x,y=(a.astype(np.float64) for a in (x,y))
    return float(x@y/np.sqrt((x@x)*(y@y)))


def quality(model,official,state,hidden,score,teacher):
    final=[]
    key=PREFIX+"embed_tokens.weight"
    weights=official.tensor(key)
    state=fork(state)
    for pos,token in enumerate(teacher):
        ref=official.project(key,hidden)
        ids=np.lexsort((np.arange(score.size),-score))[:16]
        original=official.as_float(weights[ids])
        fp16=original.astype("<f2")
        if not np.isfinite(fp16).all():
            raise ValueError("FP16 shortlist conversion overflow")
        exact_top=fp16.astype("<f4")@hidden
        selected=int(ids[np.lexsort((ids,-exact_top))[0]])
        mixed=score.copy();mixed[ids]=exact_top
        top=int(np.argmax(ref))
        final.append(dict(position=pos,teacher=token,official_top1=top,
                    w4_top1=int(np.argmax(score)),rerank_top1=selected,
                    shortlist_recall=bool(top in ids),w4_cosine=cosine(score,ref),
                    hybrid_cosine=cosine(mixed,ref),
                    nll_fp16_hybrid=lse(mixed,token),nll_w4=lse(score,token),nll_bf16=lse(ref,token)))
        if pos+1<len(teacher):
            hidden,score=model.step(token,state)
    return final


def run(a):
    official=Weight(a.source)
    model=Wave2(AuditedDense(a.source,a.weights,a.native),a.wave)
    tokenizer=Tokenizer(a.source/"tokenizer.json")
    output={"scope":"real Wave2-C99 C41 W4 target and official native MTP weights; greedy EOS masked",
            "head_scope":"same Wave2 hidden; BF16 full-vocab dot reference, shortlisted FP16 dot;"
                         "hybrid cosine/NLL replaces those 16 entries in the dense W4 scores",
            "prompts":{}}
    try:
        for name,(question,answer) in PROMPTS.items():
            ids=tokenizer.prompt(question)
            state,draft,h,scores=prefill(model,ids,True)
            plain=greedy(model,state,scores,a.rounds*4)
            facts={"question":question,"prompt_ids":ids,"prompt_tokens":len(ids),"mtp":[]}
            for k in (1,2,3):
                facts["mtp"].append(speculate(model,state,draft,h,scores,a.rounds,k,plain))
            teacher=tokenizer.plain(answer)[:a.teacher]
            rows=quality(model,official,state,h,scores,teacher)
            facts["head"]=rows
            facts["decode_example"]=decode(a.source,plain[0][:12])
            output["prompts"][name]=facts
            a.out.write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n")
            print(name, [(x["k"],x["tau"],x["exact_tokens"]) for x in facts["mtp"]],flush=True)
    finally:
        tokenizer.close()
    rows=[x for p in output["prompts"].values() for x in p["head"]]
    output["head_metrics"]={"positions":len(rows),
        "stage2_payload_bytes":16*2*model.c["hidden_size"],
        "shortlist_recall":sum(x["shortlist_recall"] for x in rows),
        "w4_top1":sum(x["w4_top1"]==x["official_top1"] for x in rows),
        "rerank_top1":sum(x["rerank_top1"]==x["official_top1"] for x in rows),
        "cosine_w4":float(np.mean([x["w4_cosine"] for x in rows])),
        "cosine_hybrid":float(np.mean([x["hybrid_cosine"] for x in rows])),
        **{stem+"_ppl":exp(float(np.mean([x["nll_"+stem] for x in rows])))
           for stem in ("w4","fp16_hybrid","bf16")}}
    a.out.write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","weights","native","wave","out"):
        p.add_argument(key,type=Path)
    p.add_argument("--rounds",type=int,default=12)
    p.add_argument("--teacher",type=int,default=12)
    run(p.parse_args())
