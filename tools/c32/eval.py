
"""Run true model traces, report quality and enumerate the fast-convert domain."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from tools.c26.evaluate import pick, prefill
from tools.c26.reference import Model, State, Weight
from tools.c28.decode_gold import state_bytes
from tools.c30.cpu import safe_fib
from tools.c32.model import AuditedDense, Wave2

SEEDS=(248045,872)
EOS=(248044,248046)


def decode(root,tokens):
    raw=json.loads((root/"tokenizer.json").read_bytes())
    vocab={v:k for k,v in raw["model"]["vocab"].items()}
    extras={t["id"]:t for t in raw["added_tokens"]}
    mapped=list(range(33,127))+list(range(161,173))+list(range(174,256))
    direct=set(mapped)
    rest=[i for i in range(256) if i not in direct]
    byte={chr(c):b for c,b in zip(mapped+list(range(256,256+len(rest))),mapped+rest)}
    out=bytearray()
    for i in tokens:
        if i in extras:
            if not extras[i].get("special"):
                out.extend(extras[i]["content"].encode("utf-8"))
        else:
            out.extend(byte[c] for c in vocab[i])
    return out.decode("utf-8",errors="replace")


def generate(model,seed,count,minimum=0,stop=False,capture=None):
    state=State()
    for token in seed:
        _,logits=model.step(token,state,capture=capture)
    first=logits.copy()
    tokens=[]
    steps=[]
    for i in range(count):
        next=pick(logits,EOS,stop and i>=minimum)
        tokens.append(next)
        steps.append(dict(index=i,token=next,logits_sha256=sha256(logits.tobytes()).hexdigest()))
        if i+1==count or stop and next in EOS:
            break
        _,logits=model.step(next,state)
    return tokens,first,steps,state


def cosine(a,b):
    a,b=(x.astype(np.float64) for x in (a,b))
    return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))


def run(args):
    size=args.model
    root=args.c26/"source"/size
    folder=args.out
    folder.mkdir(parents=True,exist_ok=True)
    w=AuditedDense(root,args.c31/"models"/f"{size}-f1-gen21.bin",args.project_lib)
    model=Wave2(w,args.wave_lib)
    prior=json.loads((args.c31/"cpu"/size/"native-result.json").read_bytes())
    old=prior["greedy"]
    capture={}
    actual,first,steps,state=generate(model,SEEDS,8,capture=capture)
    for name,row in capture.items():
        np.savez_compressed(folder/f"L{name}.npz",**row)
    (folder/"audit-8.json").write_text(json.dumps(w.audit,indent=2)+"\n")
    print(f"{size} Wave2 actual={actual} legacy={old}",flush=True)
    info=dict(model=size,seed=SEEDS,wave2=actual,legacy=old,matches_legacy=sum(a==b for a,b in zip(actual,old)),
              wave2_text=decode(root,actual),legacy_text=decode(root,old),steps=steps,state=state_bytes(state))
    (folder/"decode.json").write_text(json.dumps(info,indent=2,ensure_ascii=False)+"\n")
    if args.fib:
        reference=args.c31/"cpu"/"2B-fib"
        seed=json.loads((reference/"fib.json").read_bytes())["frozen_prompt"]
        gold=[int(i) for i in (reference/"fib.ids").read_text().split()]
        tokens,first_fib,fsteps,fs=generate(model,seed,192,minimum=64,stop=True)
        if tokens==gold:
            text=(reference/"fib.txt").read_text()
        else:
            text=decode(root,tokens)
        (folder/"fib.txt").write_text(text)
        try:
            results=safe_fib(text)
            passed=sum(x["actual"]==x["expected"] for x in results)
            invalid=None
        except (ValueError,SyntaxError,RuntimeError,NameError,TypeError) as exc:
            passed,results,invalid=0,[],str(exc)
        print(f"{size} Wave2 fib tokens={len(tokens)} tests={passed}/6 error={invalid}",flush=True)
        np.save(folder/"fib.first.npy",first_fib)
        (folder/"fib.json").write_text(json.dumps(dict(tokens=tokens,tests=results,passed=passed,
                                                      error=invalid,legacy_exact=tokens==gold,steps=fsteps),indent=2)+"\n")
    (folder/"audit.json").write_text(json.dumps(w.audit,indent=2)+"\n")
    if args.fp32:
        fp=Model(Weight(root))
        fp_ids,fp_first,_,_=generate(fp,SEEDS,8)
        info.update(fp32=fp_ids,fp32_text=decode(root,fp_ids),
                    matches_fp32=sum(a==b for a,b in zip(actual,fp_ids)),
                    first_logits_cosine_fp32=cosine(first,fp_first))
        (folder/"decode.json").write_text(json.dumps(info,indent=2,ensure_ascii=False)+"\n")
        if args.fib:
            _,_,_,fp_first=prefill(fp,seed)
            (folder/"fib-cosine.json").write_text(json.dumps(dict(first_logits_cosine_fp32=cosine(first_fib,fp_first)))+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("c31","c26","project_lib","wave_lib","out"):
        p.add_argument(name,type=Path)
    p.add_argument("model",choices=("0.8B","2B"))
    p.add_argument("--fib",action="store_true")
    p.add_argument("--fp32",action="store_true")
    args=p.parse_args()
    if args.fib and args.model!="2B":
        p.error("frozen Fibonacci prompt IDs are a 2B fixture")
    run(args)


if __name__=="__main__":
    main()
