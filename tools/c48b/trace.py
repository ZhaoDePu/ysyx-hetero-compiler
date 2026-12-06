"""Generate independently recomputed real target and tentative-slot witnesses."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from tools.c26.reference import PREFIX
from tools.c28.decode_gold import state_bytes
from tools.c32.eval import decode
from tools.c32.model import AuditedDense, Wave2
from tools.c36.speculation import fork
from tools.c42.bench import PROMPTS
from tools.c42.tokenizer import Tokenizer
from tools.c46.replay import tokens
from tools.c48a.replay import CHAT, Compact, Session
from tools.c48a.pack import EOS
from tools.c48b.repair_probe import update


BUBBLE = "请用 Python 编写完整的冒泡排序函数 bubble_sort(arr)，函数返回排序后的列表。只输出代码。"


def hashes(h, logits, s):
    return dict(token=int(logits.argmax()), logits=sha256(logits.tobytes()).hexdigest(),
                hidden=sha256(h.tobytes()).hexdigest(),
                state=sha256(json.dumps(state_bytes(s),sort_keys=True).encode()).hexdigest())


class CompactSession(Session):
    def consume(self,t,need_head):
        if self.h is not None:
            _, cache = update(self.model,t,self.h,self.draft.pos)
            self.draft.kv.setdefault("mtp.layers.0.self_attn.",[]).append((cache[:2],cache[2:]))
            self.draft.pos += 1
        self.h, scores = self.model.step(t,self.target,need_head)
        return scores


def trace(model, tok, source, ids, session, limit, select, compact=None):
    for j, t in enumerate(ids):
        scores=session.consume(t,j==len(ids)-1)
    start=fork(session.target)
    start_pos=start.pos
    seeds=[]; candidates=[]; base=[]
    for _ in range(limit):
        t=int(scores.argmax())
        if t in EOS:
            break
        dr=fork(session.draft)
        h,_=model.draft(t,session.h,dr,False)
        draft_scores=(compact.head(16384,h) if compact is not None else
                      model.lin(PREFIX+"embed_tokens",h)[select])
        guess=int(select[draft_scores.argmax()])
        seeds.append(t)
        candidates.append(guess)
        scores=session.consume(t,True)
        base.append(hashes(session.h,scores,session.target))

    trial=fork(start)
    jobs=[]
    i=0
    while i<len(seeds):
        seed,guess=seeds[i],candidates[i]
        a=fork(trial)
        h0,l0=model.step(seed,a)
        one=hashes(h0,l0,a)
        assert one==base[i]
        two=None
        keep=1
        if i+1<len(seeds) and guess not in EOS:
            b=fork(a)
            h1,l1=model.step(guess,b)
            two=hashes(h1,l1,b)
            if one["token"]==guess:
                assert two==base[i+1]
                keep=2
                a=b
        jobs.append(dict(pos=start_pos+i,prefix=keep,seed=seed,draft=guess,slots=[one,two]))
        trial=a
        i+=keep
    if base:
        assert sha256(json.dumps(state_bytes(trial),sort_keys=True).encode()).hexdigest()==base[-1]["state"]
    session.consume(248046,False)
    return dict(prompt_tokens=len(ids),input_ids=seeds,baseline=base,rounds=jobs,
                text=decode(source,seeds),start_pos=start_pos)


def run(a):
    select=np.fromfile(a.ids,"<u4")
    assert len(select)==16384
    model=Wave2(AuditedDense(a.source,a.weights,a.lib/"native.so"),a.lib/"wave.so")
    tok=Tokenizer(a.source/"tokenizer.json")
    scenarios=[("four-turns",list(CHAT),8),("bubble",[BUBBLE],160)]
    scenarios += [(n,[q],16) for n,(q,_) in PROMPTS.items()]
    result={}
    compact=Compact(a.lib/"gen3.so",a.pack) if a.pack else None
    for label, qs, limit in scenarios:
        session=CompactSession(model) if compact is not None else Session(model)
        result[label]=[]
        for i, question in enumerate(qs):
            row=trace(model,tok,a.source,tokens(tok,question,i>0),session,limit,select,compact)
            row["prompt"]=question
            result[label].append(row)
            print(label,i,len(row["input_ids"]),flush=True)
            a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    tok.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("source","weights","ids","lib","out"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--pack",type=Path)
    run(p.parse_args())
