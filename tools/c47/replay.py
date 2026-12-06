"""Run the C chat loop and shadow transactions on real model state."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import re
import subprocess
import threading

from tools.c26.reference import State
from tools.c28.decode_gold import state_bytes
from tools.c32.model import AuditedDense, Wave2
from tools.c36.speculation import fork
from tools.c44.replay import MMIO, Mail, U, load_library, program


def run(a):
    model=Wave2(AuditedDense(a.source,a.weights,a.lib/"native.so"),a.lib/"wave.so")
    lib=load_library(a.lib/"host.so")
    lib.g44_optimistic.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_void_p,U,ct.c_void_p,ct.c_void_p,
                                ct.c_void_p,ct.c_void_p]
    parsed=[program(lib,a.kit/a.model/f"{a.mode}-m{i}.g3mc.bin") for i in range(1,5)]
    plans=(ct.c_void_p*5)(None,*(ct.addressof(x[0]) for x in parsed))
    fixtures=b"What is 2+2? Answer briefly.\n"
    fixtures+="用一句话说明月亮是什么。\n".encode()
    fixtures+=b"Repeat exactly: 1 2 3 4 1 2 3 4 1 2 3 4.\nWrite Python: def f(x): return x + 1\n/quit\n"
    cache={(): (State(),0)}

    def advance(path, token):
        key=(*path,token)
        if key not in cache:
            current=fork(cache[path][0])
            _,scores=model.step(token,current)
            cache[key]=current,int(scores.argmax())
        return key,cache[key][1]

    def emulator():
        path=()

        def evaluate(commands, tokens, prefix):
            if prefix!=len(tokens) or {d.layer for d in commands}!={*range(24),255}:
                raise ValueError("unexpected active slots or prefix")
            shadow=path
            scores=[]
            for token in tokens:
                shadow,guess=advance(shadow,token)
                scores.append((guess,0))
            return scores,shadow

        def commit(shadow):
            nonlocal path
            path=shadow

        row=next(x for x in json.loads((a.kit/a.model/"pool-layout.json").read_bytes())
                  if x["context"]==1024)
        spans=[(int(r["base"],16),r["bytes"]) for r in row["regions"]]+[(0,0)]
        mm=MMIO(lib,model.c["hidden_size"],0,0,evaluate,commit,max_ctx=1024,regions=spans)
        return mm,lambda:path

    def issue(mm,seed,draft):
        mm.dev.next=seed
        ret,count,rr,mail=(U*4)(),U(),U(),Mail()
        n=mm.starts
        if lib.g44_optimistic(ct.byref(mm.dev),plans,(U*len(draft))(*draft),len(draft),
                             ret,ct.byref(count),ct.byref(rr),ct.byref(mail)):
            raise ValueError(mm.errors)
        assert mm.starts-n==1+rr.value
        return list(ret)[:count.value],rr.value

    def chat(m):
        rx,tx=os.pipe()
        reply,answers=os.pipe()
        result=[]
        p=subprocess.Popen([a.cli,"--mock","--tokenizer",a.kit/"0.8B/tokenizer-qwen35.bin",
                           "--model",a.model,"--max-ctx","1024","--max-new-tokens","8",
                           "--mtp",str(m),"--draft","ngram"],stdin=subprocess.PIPE,
                           stdout=subprocess.PIPE,pass_fds=(tx,reply),
                           env=os.environ|{"CHAT_ORACLE_QUERY":str(tx),"CHAT_ORACLE_REPLY":str(reply)})
        os.close(tx); os.close(reply)
        reader=threading.Thread(target=lambda:result.append(p.stdout.read()),daemon=True)
        reader.start()
        p.stdin.write(fixtures);p.stdin.close()
        mm,current=emulator()
        rounds=accepted=replays=0
        with os.fdopen(rx) as req,os.fdopen(answers,"w",buffering=1) as ans:
            for line in req:
                tag,*args=line.split()
                v=list(map(int,args))
                assert tag in ("S","B")
                if tag=="B":
                    assert len(v)==v[1]+2
                    out,replay=issue(mm,v[0],v[2:])
                    rounds+=1;accepted+=len(out);replays+=replay
                    print(len(out),replay,*out,file=ans)
                else:
                    out,_=issue(mm,v[0],[])
                    print(out[0],file=ans)
        assert p.wait(timeout=10)==0
        reader.join(5)
        wire=result[0].decode("utf8")
        bodies=re.findall(r"user> \n(.*?)\nprefill ",wire,re.S)
        assert len(bodies)==4
        (a.output.parent/f"{a.model}-m{m}.wire").write_text(wire)
        return current(),bodies,dict(m=m,rounds=rounds,accepted=accepted,replays=replays,
                     starts=mm.starts,tau=accepted/rounds if rounds else None)

    base,body,b=chat(1)
    print("M1",a.model,len(base),flush=True)
    ledger=[b]
    for m in (2,4):
        value,text,metrics=chat(m)
        assert value==base and body==text
        assert state_bytes(cache[value][0])==state_bytes(cache[base][0])
        ledger.append(metrics)
        print(a.model,metrics,flush=True)

    # Forced both branches on real logits, independent of n-gram availability.
    directed=[]
    for m in (2,4):
        for k in range(1,m+1):
            mm,current=emulator()
            start=0
            for token in base[:20]:
                issue(mm,token,[])
                start+=1
            target=base[start]
            path=base[:start]
            proposals=[]
            for i in range(m-1):
                path,guess=advance(path,target if i==0 else proposals[-1])
                proposals.append(guess if i+1!=k else (guess+1)%248320)
            values,replay=issue(mm,target,proposals)
            check=base[:start]
            last=target
            expected=[]
            for i in range(k):
                check,last=advance(check,last)
                expected.append(last)
            assert len(values)==k and replay==int(k<m) and expected==values and check==current()
            assert state_bytes(cache[check][0])==state_bytes(cache[current()][0])
            directed.append({"m":m,"k":k,"replays":replay})
    a.output.write_text(json.dumps({"model":a.model,"committed_tokens":len(base),"baseline_output":body,
                                   "ngram":ledger,"directed":directed,"state_exact":True},
                                   indent=2,ensure_ascii=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True)
    p.add_argument("--mode",required=True)
    for name in ("source","weights","lib","kit","cli","output"):
        p.add_argument("--"+name,type=Path,required=True)
    run(p.parse_args())
