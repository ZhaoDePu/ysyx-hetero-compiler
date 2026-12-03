"""Real prompt quality and native MTP recurrence replay."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from tools.c26.reference import Model, State, Weight


def pick(logits,stops,allow):
    if not allow:
        logits=logits.copy()
        logits[list(stops)]=-np.inf
    return int(np.argmax(logits))


def lse(x,i):
    m=float(np.max(x))
    return float(m+np.log(np.exp(x.astype(np.float64)-m).sum())-x[i])


def prefill(model,ids,mtp=False):
    st,ds=State(),State()
    ds.pos=1
    h=None
    for i,t in enumerate(ids):
        if mtp and h is not None:
            model.draft(t,h,ds,False)
        h,scores=model.step(t,st,i+1==len(ids))
    return st,ds,h,scores


def exact_state(a,b):
    if a.pos!=b.pos or a.linear.keys()!=b.linear.keys() or a.kv.keys()!=b.kv.keys():
        return False
    for k,state in a.linear.items():
        if any(not np.array_equal(x,y) for x,y in zip(state,b.linear[k])):
            return False
    return all(len(a.kv[k])==len(b.kv[k]) and np.array_equal(a.kv[k],b.kv[k]) for k in a.kv)


def mtp_run(model,ids,n,k,stops):
    st,ds,h,logits=prefill(model,ids,True)
    delivered=[]
    accepted=[]
    tally=0
    for _ in range(n):
        start,ds_start=st.snapshot(),ds.snapshot()
        cur=pick(logits,stops,False)
        draft_inputs=[cur]
        dh=h
        for _ in range(k):
            dh,dl=model.draft(draft_inputs[-1],dh,ds)
            draft_inputs.append(pick(dl,stops,False))
        trial=[model.step(t,st) for t in draft_inputs]
        j=0
        for (_,score), next_proposal in zip(trial,draft_inputs[1:]):
            if pick(score,stops,False)!=next_proposal:
                break
            j+=1
        if j<k:
            st.restore(start)
            replay=[model.step(t,st) for t in draft_inputs[:j+1]]
            if any(not np.array_equal(x[1],y[1]) for x,y in zip(replay,trial)):
                raise AssertionError("logits mismatch after DeltaNet rewind")
        else:
            replay=trial
        ds.restore(ds_start)
        for token,(new_hidden,_) in zip(draft_inputs,replay):
            model.draft(token,h,ds,False)
            h=new_hidden
        logits=replay[-1][1]
        delivered.extend(draft_inputs[:j+1])
        accepted.append(j)
        tally+=j<k
    gold,_,_,nl=prefill(model,ids)
    truth=[]
    for _ in delivered:
        t=pick(nl,stops,False)
        truth.append(t)
        _,nl=model.step(t,gold)
    if truth!=delivered or not exact_state(gold,st):
        raise AssertionError("MTP token or final recurrent state drift")
    return dict(tokens=len(delivered),matched=len(delivered),rounds=n,tau=len(delivered)/n,
                rejected_rounds=tally,prefix=accepted,generated=delivered)


def writecsv(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","prompts","out","pack","library","fp","fib-check"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--mtp",action="store_true")
    p.add_argument("--rounds",type=int,default=4)
    p.add_argument("--names",nargs="*")
    a=p.parse_args()
    from tokenizers import Tokenizer
    a.out.mkdir(parents=True,exist_ok=True)
    tok=Tokenizer.from_file(str(a.source/"tokenizer.json"))
    model=Model(Weight(a.source,a.pack,a.library))
    ps=json.loads(a.prompts.read_text())
    stops=tuple(tok.token_to_id(t) for t in ("<|endoftext|>","<|im_end|>"))
    allrows=[]
    for pr in ps:
        name=pr["name"]
        if a.names and name not in a.names:
            continue
        prompt=f'<|im_start|>user\n{pr["prompt"]}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        ids=tok.encode(prompt,add_special_tokens=False).ids
        if a.mtp:
            for k in range(1,5):
                out=mtp_run(model,ids,a.rounds,k,stops)
                print(name,k,out["matched"],out["tau"],flush=True)
                (a.out/f"{name}-k{k}.json").write_text(json.dumps(out,indent=2)+"\n")
            continue
        st,_,_,scores=prefill(model,ids)
        np.save(a.out/f"{name}.first.npy",scores,allow_pickle=False)
        saved=st.snapshot()
        initial=scores
        got=[]
        native_nll=0.0
        cap=96 if name in ("amphibian","dry","chairs") else pr["maximum"]
        for i in range(cap):
            t=pick(scores,stops,i>=pr["minimum"])
            got.append(t)
            if not a.fp and i<24:
                native_nll+=lse(scores,t)
            if t in stops or i+1==cap:
                break
            _,scores=model.step(t,st)
        text=tok.decode(got,skip_special_tokens=True)
        (a.out/f"{name}.txt").write_text(text,encoding="utf-8")
        if name in ("amphibian","dry","chairs"):
            (a.out/f"{name}-48.txt").write_text(tok.decode(got[:48],skip_special_tokens=True),encoding="utf-8")
        (a.out/f"{name}.ids").write_text("\n".join(map(str,got))+"\n")
        fib=""
        if name=="fib":
            run=subprocess.run([sys.executable,"-I","-B",str(a.fib_check),str(a.out/f"{name}.txt")],
                               capture_output=True,text=True,timeout=5)
            (a.out/"fib-check.log").write_text(run.stdout+run.stderr)
            fib=6 if run.returncode==0 else 0
        row=dict(prompt=name,prompt_tokens=len(ids),generated=len(got),fib=fib,cosine="",top1="",teacher=0,nll="")
        if a.fp:
            ref=np.load(a.fp/f"{name}.first.npy").astype(np.float64)
            x=np.load(a.out/f"{name}.first.npy").astype(np.float64)
            row["cosine"]=float(x@ref/(np.linalg.norm(x)*np.linalg.norm(ref)))
            row["top1"]=int(x.argmax()==ref.argmax())
        corpus=a.fp if a.fp else a.out
        teacher=[int(t) for t in (corpus/f"{name}.ids").read_text().split()][:24]
        if a.fp:
            st.restore(saved)
            scores=initial
            total=0.0
            for i,t in enumerate(teacher):
                total+=lse(scores,t)
                if i+1<len(teacher):
                    _,scores=model.step(t,st)
        else:
            total=native_nll
        row["teacher"],row["nll"]=len(teacher),total
        allrows.append(row)
        writecsv(a.out/"quality.csv",allrows)
        print(row,flush=True)


if __name__=="__main__":
    main()
