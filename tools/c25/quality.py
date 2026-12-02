"""Full-prompt quality and teacher-forced scoring on an official continuation corpus."""
import argparse
import json
from pathlib import Path
import numpy as np
from tools.c23_qwen15b_eval import Integer, save
from tools.c24.attention import table
from tools.c23_qwen15b import Official, fp32, validate, D, HEADS, KV_HEADS, H


def cross_entropy(logits, next_ids):
    logits=logits.astype(np.float64)
    peak=logits.max(axis=-1)
    return peak+np.log(np.exp(logits-peak[:,None]).sum(axis=-1))-logits[np.arange(len(logits)),next_ids]


def corpus(prompts, ref):
    for p in prompts:
        then=[int(x) for x in (ref/f"{p['name']}.ids").read_text().split()][:24]
        yield p,then


def floating(a, prompts):
    model=Official(validate(a.official))
    out=[]
    for p,then in corpus(prompts,a.reference):
        ids=p["ids"]+then[:-1]
        pos=np.arange(len(ids))
        mask=pos[:,None]<pos
        def attention(_layer,q,k,v):
            key=np.repeat(k,HEADS//KV_HEADS,axis=1).transpose(1,2,0)
            val=np.repeat(v,HEADS//KV_HEADS,axis=1).transpose(1,0,2)
            score=q.transpose(1,0,2)@key/np.sqrt(np.float32(D))
            score[:,mask]=-np.inf
            score-=score.max(axis=-1,keepdims=True)
            np.exp(score,out=score)
            score/=score.sum(axis=-1,keepdims=True)
            return (score@val).transpose(1,0,2).reshape(len(ids),H)
        x=model.layers(fp32(model.embedding[ids]),pos,attention)[-len(then):]
        scores=model.head(x)
        loss=cross_entropy(scores,then)
        np.save(a.out/f"{p['name']}.truth-logits",scores,allow_pickle=False)
        out.append(dict(prompt=p["name"],tokens=len(then),nll=float(loss.sum()),
                        ppl=float(np.exp(loss.mean())),top1_on_corpus=int(np.sum(scores.argmax(axis=1)==then))))
        print(out[-1],flush=True)
    table(a.out/"ppl.csv",out)


def quantized(a,prompts,driver_factory=Integer):
    driver=driver_factory(a.library,a.weights)
    seqs=[]
    for p in prompts:
        name=p["name"]
        seqs.append(driver.generate(p["ids"],p["minimum"],p["maximum"],a.out/f"{name}.first-logits"))
        print(name,len(seqs[-1]),flush=True)
    original = a.reference
    if getattr(a, "no_cross_model", False):
        a.reference = None
    try:
        save(a,[(p["name"],p["prompt"],p["minimum"],p["maximum"]) for p in prompts],seqs)
    finally:
        a.reference = original
    rows=[]
    for p,then in corpus(prompts,a.reference):
        driver.lib.q15_reset(driver.state)
        for t in p["ids"][:-1]: driver.step(t,False)
        scores=[]
        for tok in [p["ids"][-1]]+then[:-1]:
            driver.step(tok,True)
            scores.append(driver.score.copy())
        scores=np.array(scores,dtype=np.float64)/65536
        loss=cross_entropy(scores,then)
        rows.append(dict(prompt=p["name"],tokens=len(then),nll=float(loss.sum()),
                         ppl=float(np.exp(loss.mean())),top1_on_corpus=int(np.sum(scores.argmax(axis=1)==then))))
    table(a.out/"ppl.csv",rows)
    driver.lib.q15_close(driver.state)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("prompts","reference","out","official","weights","library","tokenizer","fib-check"):
        p.add_argument("--"+k,type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    prompts=json.loads(a.prompts.read_text())
    (floating if a.official else quantized)(a,prompts)


if __name__=="__main__":
    main()
