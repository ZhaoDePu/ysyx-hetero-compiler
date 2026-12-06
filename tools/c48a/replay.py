"""Real-weight Wave2-C99 draft quality and greedy causal prefix verification."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
import mmap
from pathlib import Path

import numpy as np

from tools.c26.reference import PREFIX, State
from tools.c28.decode_gold import state_bytes
from tools.c32.eval import decode
from tools.c32.model import AuditedDense, Wave2, f32, ptr
from tools.c36.speculation import fork
from tools.c42.bench import PROMPTS
from tools.c42.tokenizer import Tokenizer
from tools.c42.wimage import HEAD
from tools.c46.replay import tokens
from tools.c48a.pack import EOS, WIDTHS


CHAT = ("What is 2+2? Answer briefly.", "用一句话说明月亮是什么。",
        "Repeat exactly: 1 2 3 4 1 2 3 4 1 2 3 4.",
        "Write Python bubble sort. Code only.")
BUBBLE = "Write Python bubble sort. Code only."
MINIMAL = "Write a minimal Python bubble_sort(a) function. Return a. No example."


class Compact:
    def __init__(self, library, folder):
        self.library = ct.CDLL(str(library))
        self.project = self.library.gen3_tc_w4
        self.project.argtypes = [ct.c_void_p]*2 + [ct.c_uint]*3 + [ct.c_void_p]*3
        self.project.restype = ct.c_int
        self.buffers = {}
        self.info = json.loads((folder/"image.json").read_bytes())
        for n in ("body.w4","body.meta",*(f"{count}/head.{ext}" for count in WIDTHS[:-1]
                                        for ext in ("w4","meta"))):
            with (folder/n).open("rb") as f:
                self.buffers[n] = mmap.mmap(f.fileno(),0,access=mmap.ACCESS_COPY)

    def call(self, files, offsets, rows, values):
        x = f32(values)
        dst = np.empty(rows, "<i4")
        bases = [ct.addressof(ct.c_char.from_buffer(self.buffers[n]))+o
                 for n, o in zip(files,offsets)]
        audit=(ct.c_uint64*3)()
        if self.project(*bases,rows,len(x),1,ptr(x),ptr(dst),audit):
            raise ValueError("Gen3 W4 engine model rejected the image")
        return dst

    def body(self,key,x):
        r = self.info["body"][key]
        return self.call(("body.w4","body.meta"),(r["weight_offset"],r["meta_offset"]),r["n"],x)

    def head(self,count,x):
        return self.call((f"{count}/head.w4",f"{count}/head.meta"),(0,0),count,x)


class ProbeWeight(AuditedDense):
    def project(self,key,x):
        result = super().project(key,x)
        if self.probe is not None and key.startswith("mtp."):
            raw = self.probe.body(key,x)
            assert np.array_equal(raw.astype(np.float32)*np.float32(2**-16),result),key
            self.captured[key] = (x.copy(),raw)
        return result


class Session:
    def __init__(self,model):
        self.model = model
        self.target = State()
        self.draft = State()
        self.draft.pos = 1
        self.h = None

    def consume(self,t,need_head):
        if self.h is not None:
            self.model.draft(t,self.h,self.draft,False)
        self.h, scores = self.model.step(t,self.target,need_head)
        return scores

    def sample(self,ids,limit):
        for j,t in enumerate(ids):
            scores = self.consume(t,j+1==len(ids))
        start = fork(self.target)
        canonical, gold = [], []
        for _ in range(limit):
            t = int(scores.argmax())
            if t in EOS:
                break
            gold.append(t)
            canonical.append((self.h,fork(self.draft)))
            scores = self.consume(t,True)
        end = state_bytes(self.target)
        if self.h is not None:
            self.consume(248046,False)
        return start,canonical,gold,end


def proposal_levels(model,canonical,gold,subsets,spot):
    """Replay only reached prefixes. Tokens after the first mismatch are discarded."""
    proposals = {}
    for pos,(start_hidden,draft) in enumerate(canonical):
        hidden, state = start_hidden,fork(draft)
        for depth in range(1,min(4,len(gold)-pos)):
            t = gold[pos+depth-1]
            hidden, _ = model.draft(t,hidden,state,False)
            all_scores = model.lin(HEAD.removesuffix(".weight"),hidden)
            best = int(all_scores.argmax())
            if spot is not None:
                spot(hidden,all_scores,best)
                spot = None
            proposals[pos,depth] = {
                n:int(ids[all_scores[ids].argmax()]) for n,ids in subsets.items()
            } | {WIDTHS[-1]:best}
    return proposals


def schedule(gold,proposals,width,m):
    events = []
    i = 0
    while i < len(gold):
        slots = min(m,len(gold)-i)
        n, misses = 1,0
        off = None
        for depth in range(1,slots):
            all_preds = proposals[i,depth]
            pred = all_preds[width]
            misses += pred!=all_preds[WIDTHS[-1]]
            if gold[i+depth]!=pred:
                off=pred
                break
            n += 1
        events.append({"at":i,"m":slots,"prefix":n,"first_miss":off,
                       "shortlist_top1_misses":misses,"checked_proposals":n-(off is None)})
        i += n
    assert [t for e in events for t in gold[e["at"]:e["at"]+e["prefix"]]] == gold
    return events


def strict_probe(model,start,gold,events):
    """Independently run tentative suffix and replay, then compare serial state."""
    result=[]
    for m in (2,3,4):
        choices = [(width,e) for width,mode,batch in events if mode==m for e in batch if e["m"]==m]
        for reject in (False,True):
            sample=next(((w,e) for w,e in choices if (e["prefix"]<m)==reject), None)
            if sample is None:
                continue
            width,e=sample
            offset,prefix=e["at"],e["prefix"]
            prior=fork(start)
            for t in gold[:offset]:
                model.step(t,prior,False)
            truth=fork(prior); work=fork(prior)
            start_bytes=state_bytes(prior)
            serial=[]
            checkpoints=[]
            for t in gold[offset:offset+prefix]:
                end=model.step(t,truth,True)
                serial.append(tuple(x.tobytes() for x in end))
                checkpoints.append(state_bytes(truth))
            for i in range(m):
                # The actual first miss is retained. Later suffix slots cannot repair it;
                # use the canonical tail to stress writes past the accepted prefix.
                t=e["first_miss"] if i==prefix else gold[offset+i]
                row=model.step(t,work,True)
                if i<prefix:
                    assert tuple(x.tobytes() for x in row)==serial[i]
                    assert state_bytes(work)==checkpoints[i]
            if reject:
                assert e["first_miss"]!=int(np.frombuffer(serial[-1][1],"<f4").argmax())
                assert state_bytes(prior)==start_bytes
                retry=fork(prior)
                for t,reference in zip(gold[offset:offset+prefix],serial):
                    assert tuple(x.tobytes() for x in model.step(t,retry,True))==reference
                assert state_bytes(retry)==checkpoints[-1]
            else:
                assert state_bytes(work)==checkpoints[-1]
            result.append({"width":width,"m":m,"prefix":prefix,"reject":reject,
                           "target_logits_and_state_exact":True})
    return result


def main(a):
    a.out.mkdir()
    comp=Compact(a.lib/"gen3.so",a.pack)
    weight=ProbeWeight(a.source,a.weights,a.lib/"native.so")
    weight.probe=None
    model=Wave2(weight,a.lib/"wave.so")
    tok=Tokenizer(a.source/"tokenizer.json")
    subsets={n:np.fromfile(a.pack/f"{n}/global-id.u32","<u4") for n in WIDTHS[:-1]}
    traces=[]
    first_vector=True
    chat=Session(model)
    groups=[
        ("chat",chat,[(f"turn{i+1}",p,12) for i,p in enumerate(CHAT)]),
        ("code",Session(model),[("bubble",BUBBLE if a.only_bubble else MINIMAL,a.code_limit)]),
        *((name,Session(model),[(name,question,16)])
          for name,(question,_) in PROMPTS.items()),
    ]

    def capture(canonical,gold):
        if not gold:
            raise ValueError("expected benchmark tokens")
        hidden, cache=canonical[0]
        embedding=model.w.embed(gold[0])
        e=model.norm("mtp.pre_fc_norm_embedding",embedding)
        h=model.norm("mtp.pre_fc_norm_hidden",hidden)
        weight.captured={}
        weight.probe=comp
        try:
            d, full=model.draft(gold[0],hidden,fork(cache),True)
        finally:
            weight.probe=None
        payload={"hidden":hidden,"embedding":embedding,"pre_fc_embedding":e,"pre_fc_hidden":h,
                 "final_draft_hidden":d,"full_top1":np.asarray([full.argmax()],"<u4")}
        for name,(x,out) in weight.captured.items():
            key=name.removeprefix("mtp.").removesuffix(".weight")
            payload[key+"_input.f32"]=x
            payload[key+"_out.q16"]=out
        for count,ids in subsets.items():
            raw=comp.head(count,d)
            assert np.array_equal(raw.astype(np.float32)*np.float32(2**-16),full[ids])
            payload[f"head_{count}.q16"]=raw
            payload[f"head_{count}_top1"]=np.asarray([ids[raw.argmax()]],"<u4")
        for name, tensor in payload.items():
            np.ascontiguousarray(tensor).tofile(a.out/f"{name}.bin")
        (a.out/"vectors.json").write_text(json.dumps({"token":gold[0],"cache_before":cache.pos,
          "shapes":{n:[list(t.shape),t.dtype.str,sha256(t.tobytes()).hexdigest()] for n,t in payload.items()},
          "scope":"Actual model TCM/MTP inputs; Gen3 C99 compact matrices vs native dense; no RTL issue."},
          indent=2)+"\n")
        print("PASS eight compact MTP projections and three shortlist heads vs dense reference",flush=True)

    for group,session,turns in groups:
        if a.only_bubble and group=="code":
            turns=[row for row in turns if row[0]=="bubble"]
        if a.only_bubble and (group!="code" or not turns):
            continue
        for i,(name,prompt,limit) in enumerate(turns):
            ids=tokens(tok,prompt,i>0)
            start,canonical,gold,end=session.sample(ids,limit)
            spot = None
            if first_vector:
                capture(canonical,gold)
                first_vector=False
            if group=="code":
                def spot(h,score,_):
                    for width,subset in subsets.items():
                        assert np.array_equal(comp.head(width,h).astype(np.float32)*np.float32(2**-16),score[subset])
            proposal=proposal_levels(model,canonical,gold,subsets,spot)
            events=[(width,m,schedule(gold,proposal,width,m)) for width in WIDTHS for m in (2,3,4)]
            probes=strict_probe(model,start,gold,events) if group=="chat" and i==0 else []
            traces.append(dict(group=group,case=name,prompt=prompt,limit=limit,prompt_tokens=len(ids),tokens=gold,
              output=decode(a.source,gold),committed_state_sha256=sha256(json.dumps(end,sort_keys=True).encode()).hexdigest(),
              schedules=[dict(width=w,m=m,events=e) for w,m,e in events],independent_probes=probes))
            (a.out/"traces.json").write_text(json.dumps(traces,ensure_ascii=False,indent=2)+"\n")
            print(group,name,len(gold),"PASS",flush=True)
    tok.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","weights","lib","pack","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--code-limit",type=int,default=112)
    p.add_argument("--only-bubble",action="store_true")
    main(p.parse_args())
