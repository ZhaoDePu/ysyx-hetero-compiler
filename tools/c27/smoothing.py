"""Calibrate dyadic, GQA-consistent RoPE-pair gains and measure the KV8 ablation."""
import argparse
import csv
import json
from pathlib import Path
from math import exp

import numpy as np

from tools.c11_qwen_export import fp32
from tools.c23_qwen15b import CALIBRATION, Official, H, HEADS, KV_HEADS, D, validate
from tools.c26.evaluate import lse
from tools.c26.reference import Model, State, Weight, kv8, sigmoid, PREFIX


def pow2_gain(peak,rot):
    target=np.maximum(0.125,2*np.median(peak,axis=-1,keepdims=True))
    shift=np.clip(np.ceil(np.log2(np.maximum(1,peak/target))),0,4).astype(int)
    # Adjacent halves of a rotated pair must share a gain.
    paired=np.maximum(shift[:,:rot//2],shift[:,rot//2:rot])
    shift[:,:rot//2]=paired
    shift[:,rot//2:rot]=paired
    return np.exp2(shift).astype(np.float32)


def paired(peak,rot):
    return pow2_gain(peak,rot)


def parts(q,k,g):
    qp=q*np.repeat(g,q.shape[-2]//k.shape[-2],axis=0)
    return qp,k/g


def softmax(x):
    x=x.astype(np.float64)
    x-=x.max()
    p=np.exp(x)
    return p/p.sum(),x-np.log(p.sum())


def score(a,b,token):
    pa,la=softmax(a)
    _,lb=softmax(b)
    a,b=a.astype(np.float64),b.astype(np.float64)
    return float(pa@(la-lb)),float(a@b/(np.linalg.norm(a)*np.linalg.norm(b))),lse(b,token)


class Probe(Model):
    def __init__(self,weight,mode,gains=None):
        super().__init__(weight)
        self.mode=mode
        self.gains=gains or {}
        self.peaks={}
        self.score_drift=0.0

    def attention(self,s,x,state,capture=None):
        q,g=np.split(self.lin(s+"q_proj",x).reshape(self.h,2*self.d),2,axis=-1)
        q=self.rope(self.norm(s+"q_norm",q),state.pos)
        k=self.rope(self.norm(s+"k_norm",self.lin(s+"k_proj",x).reshape(self.kvh,self.d)),state.pos)
        v=self.lin(s+"v_proj",x).reshape(self.kvh,self.d)
        if self.mode=="collect":
            self.peaks[s]=np.maximum(self.peaks.get(s,0),np.abs(k))
        elif self.mode=="smooth":
            pre=q.reshape(self.kvh,self.h//self.kvh,self.d)@k[:,None,:].transpose(0,2,1)
            q,k=parts(q,k,self.gains[s])
            post=q.reshape(self.kvh,self.h//self.kvh,self.d)@k[:,None,:].transpose(0,2,1)
            self.score_drift=max(self.score_drift,float(np.max(np.abs(pre-post))))
        if self.mode in ("kv8","smooth"):
            k,v=kv8(k),kv8(v)
        window=state.kv.setdefault(s,[])
        window.append((k,v))
        keys,values=(np.asarray(t).transpose(1,0,2) for t in zip(*window))
        qp=q.reshape(self.kvh,self.h//self.kvh,self.d)
        scores=(qp@keys.transpose(0,2,1))/np.float32(np.sqrt(self.d))
        p=np.exp(scores-scores.max(axis=-1,keepdims=True))
        p/=p.sum(axis=-1,keepdims=True)
        mix=(p@values).reshape(self.h,self.d)
        return self.lin(s+"o_proj",(mix*sigmoid(g)).ravel())


def q35(a,prompts):
    from tokenizers import Tokenizer
    t=Tokenizer.from_file(str(a.source/"tokenizer.json"))
    w=Weight(a.source,a.image,a.library)
    collector=Probe(w,"collect")
    for txt in CALIBRATION[:6]+CALIBRATION[-4:]:
        st=State()
        for v in t.encode(txt).ids:
            collector.step(v,st,False)
    gains={k:paired(peak,collector.rdim) for k,peak in collector.peaks.items()}
    modes=[Probe(w,name,gains) for name in ("float","kv8","smooth")]
    outputs=[]
    for pr in prompts:
        key=pr["name"]
        text=f'<|im_start|>user\n{pr["prompt"]}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        ids=t.encode(text,add_special_tokens=False).ids
        teacher=[int(i) for i in (a.teacher/f"{key}.ids").read_text().split()][:24]
        sums=np.zeros((3,3),np.float64)
        states=[State() for _ in modes]
        for token in ids[:-1]:
            for m,st in zip(modes,states):
                m.step(token,st,False)
        for i,(token,goal) in enumerate(zip(ids[-1:]+teacher[:-1],teacher)):
            vals=[m.step(token,st)[1] for m,st in zip(modes,states)]
            sums+=np.array([score(vals[0],x,goal) for x in vals])
        outputs.extend(rows("Q35-2B-W4+A8",key,sums,len(teacher)))
        print(key,len(teacher),flush=True)
    return gains,outputs,modes[-1].score_drift


def q25(a,prompts):
    model=Official(validate(a.source))
    with np.load(a.calibration) as cache:
        gains={}
        for i in range(28):
            raw=cache[f"rope/k/{i}"]
            gains[i]=paired(np.concatenate((raw,raw),axis=-1),D)
    tracks=[]
    ids=[]
    for pr in prompts:
        name=pr["name"]
        target=[int(t) for t in (a.teacher/f"{name}.ids").read_text().split()][:24]
        start=len(ids)+len(pr["ids"])-1
        ids.extend(pr["ids"]+target[:-1])
        tracks.append((name,start,target))
    positions=np.concatenate([np.arange(len(pr["ids"])+len(target)-1) for pr,(_,_,target) in zip(prompts,tracks)])
    owner=np.repeat(np.arange(len(prompts)),[len(pr["ids"])+len(target)-1 for pr,(_,_,target) in zip(prompts,tracks)])
    mask=(owner[:,None]!=owner)|(positions[:,None]<positions)
    drift=0.0
    # A separate full graph replay per mode preserves cross-layer KV errors.
    def attn(mode,i,q,k,v):
        nonlocal drift
        q_original,k_original=q,k
        if mode=="smooth":
            q,k=parts(q,k,gains[i])
            before=q_original.reshape(-1,KV_HEADS,HEADS//KV_HEADS,D)
            after=q.reshape(-1,KV_HEADS,HEADS//KV_HEADS,D)
            d1=(before*k_original[:,:,None,:]).sum(-1)
            d2=(after*k[:,:,None,:]).sum(-1)
            drift=max(drift,float(np.max(np.abs(d1-d2))))
        if mode!="float":
            k,v=kv8(k),kv8(v)
        keys=np.repeat(k,HEADS//KV_HEADS,axis=1).transpose(1,2,0)
        values=np.repeat(v,HEADS//KV_HEADS,axis=1).transpose(1,0,2)
        scores=q.transpose(1,0,2)@keys/np.float32(np.sqrt(D))
        scores[:,mask]=-np.inf
        scores-=scores.max(-1,keepdims=True)
        np.exp(scores,out=scores)
        scores/=scores.sum(-1,keepdims=True)
        return (scores@values).transpose(1,0,2).reshape(-1,H)
    selected=[i for _,start,target in tracks for i in range(start,start+len(target))]
    logits=[]
    for mode in ("float","kv8","smooth"):
        x=model.layers(fp32(model.embedding[np.asarray(ids)]),positions,lambda i,q,k,v:attn(mode,i,q,k,v))
        logits.append(model.head(x[selected]))
        print(mode,len(selected),flush=True)
    outputs=[]
    cursor=0
    for name,_,target in tracks:
        sums=np.zeros((3,3),np.float64)
        for token in target:
            sums+=np.array([score(logits[0][cursor],x[cursor],token) for x in logits])
            cursor+=1
        outputs.extend(rows("Q25-1.5B-FP32",name,sums,len(target)))
    return gains,outputs,drift


def rows(model,name,sums,n):
    return [dict(model=model,prompt=name,mode=m,tokens=n,kl_mean=float(v[0]/n),cos_mean=float(v[1]/n),
                 sum_nll=float(v[2]),ppl=exp(v[2]/n)) for m,v in zip(("float","kv8","smooth"),sums)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","teacher","prompts","image","library","calibration","out"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--model",choices=("25","35"),required=True)
    a=p.parse_args()
    prompts=json.loads(a.prompts.read_text())
    gains,result,drift=(q25 if a.model=="25" else q35)(a,prompts)
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"gains.json").write_text(json.dumps(dict(score_drift=drift,gains={str(k):v.tolist() for k,v in gains.items()},
                       nonunit=sum(int((v>1).sum()) for v in gains.values())),separators=(",",":"))+"\n")
    with (a.out/"smoothing.csv").open("w",newline="") as f:
        cw=csv.DictWriter(f,list(result[0]))
        cw.writeheader()
        cw.writerows(result)


if __name__=="__main__":
    main()
