"""Drive the actual C streaming CLI via C44 MMIO and real Qwen3.5 weights."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import threading

from tools.c11_qwen_tokenizer import bytes_to_chars
from tools.c26.reference import State
from tools.c28.decode_gold import digest, state_bytes
from tools.c32.model import AuditedDense, Wave2
from tools.c42.replay import WImage
from tools.c42.tokenizer import Tokenizer
from tools.c44.replay import MMIO, Mail, U, load_library, program

EOS, IM_START, IM_END = 248044, 248045, 248046
ENGLISH = "What is 2 plus 2? Answer briefly."
CHINESE = "请用一句话说明月亮是什么。"
LONG = ("1 2 3 4 5 6 7 8 9 0 " * 7) + "What was the first number?"


def tokens(tok, prompt, continued):
    result = tok.plain("\n") if continued else []
    return (result + [IM_START] + tok.plain("user\n"+prompt) + [IM_END] +
            tok.plain("\n") + [IM_START] + tok.plain("assistant\n") +
            [tok.special["<think>"]] + tok.plain("\n\n") +
            [tok.special["</think>"]] + tok.plain("\n"))


def evaluate(a):
    raw = json.loads((a.source/"tokenizer.json").read_bytes())
    byte = {c:i for i,c in bytes_to_chars().items()}
    pieces = {j:bytes(byte[c] for c in word) for word,j in raw["model"]["vocab"].items()}
    pieces.update({x["id"]:x["content"].encode() for x in raw["added_tokens"] if not x["special"]})
    tok=Tokenizer(a.source/"tokenizer.json")
    lib=load_library(a.host)
    plan,storage=program(lib,a.program)
    baseline=Wave2(AuditedDense(a.source,a.weights,a.native),a.wave)
    compact=Wave2(WImage(a.source,a.weights,a.native,a.wimage,a.golden),a.wave)
    ledger=next(r for r in json.loads(a.layout.read_bytes()) if r["context"]==a.ctx)
    regs=[(int(r["base"],16),r["bytes"]) for r in ledger["regions"]]+[(0,0)]
    starts=0
    anchors=[]

    def new_session(golden=None):
        active,verification=State(),State()

        def compute(commands, issued, prefix):
            nonlocal starts
            assert prefix==1 and {d.layer for d in commands}==set(range(24))|{255}
            pos=active.pos
            inp=issued[0]
            h,logits=baseline.step(inp, active)
            top=int(logits.argmax())
            if golden:
                gold=golden[pos]
                assert (pos,inp,top)==(gold["position"],gold["input"],gold["token"])
                assert digest(h)==gold["hidden_sha256"] and digest(logits)==gold["logits_sha256"]
                assert state_bytes(active)==gold["state"]
            if pos<=1 or pos in (127,128,160) or golden:
                # Execute the compact packing through every step up to the
                # anchor so the compared recurrent state has a real history.
                if verification.pos<pos:
                    for token in prior[verification.pos:]:
                        compact.step(token,verification)
                hh,ll=compact.step(inp,verification)
                assert hh.tobytes()==h.tobytes() and ll.tobytes()==logits.tobytes()
                assert state_bytes(active)==state_bytes(verification)
                anchors.append(pos)
            prior.append(inp)
            starts+=1
            return [(top,int(float(logits[top])*65536))],active

        prior=[]
        mm=MMIO(lib,baseline.c["hidden_size"],0,0,compute,lambda _:None,max_ctx=a.ctx,regions=regs)
        return mm,active

    def exec_step(mm,want):
        mm.dev.next=want
        values,count,mail=(U*4)(),U(),Mail()
        if lib.g44_step(ct.byref(mm.dev),ct.byref(plan),None,0,values,ct.byref(count),ct.byref(mail)):
            raise AssertionError(mm.errors)
        assert count.value==1
        return values[0]

    gold=a.gold_trace
    golden_verified=0
    if gold:
        steps=json.loads(gold.read_bytes())["steps"]
        mm,_=new_session(steps)
        for row in steps:
            exec_step(mm,row["input"])
            golden_verified+=1
        print("C41 position 0..7 hidden/logits/DN/Conv/KV hashes match",flush=True)

    prompts=[ENGLISH,LONG,"/reset",CHINESE] if a.model=="0.8B" else [ENGLISH,"/reset",CHINESE]
    requests,query=os.pipe()
    reply,answers=os.pipe()
    data=[]
    with a.output.with_suffix(".stderr").open("wb") as err:
        proc=subprocess.Popen([a.cli,"--mock","--tokenizer",a.tokenizer,"--model",a.model,
                               "--max-ctx",str(a.ctx),"--max-new-tokens","16","--plan-mode",a.mode],
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,
                              pass_fds=(query,reply),env=os.environ|{"CHAT_ORACLE_QUERY":str(query),
                                                                  "CHAT_ORACLE_REPLY":str(reply)})
        os.close(query)
        os.close(reply)
        collector=threading.Thread(target=lambda:data.append(proc.stdout.read()),daemon=True)
        collector.start()
        proc.stdin.write(("\n".join([*prompts,"/quit"])+"\n").encode())
        proc.stdin.close()
        mm,active=new_session()
        turns=[]
        pending_reset=False
        with os.fdopen(requests) as request, os.fdopen(answers,"w",buffering=1) as answer:
            def push(want):
                got=request.readline()
                assert got==f"S {want}\n",(got,want,active.pos)
                pred=exec_step(mm,want)
                print(pred,file=answer)
                return pred

            for prompt in prompts:
                if prompt=="/reset":
                    assert request.readline()=="R\n"
                    mm,active=new_session()
                    pending_reset=True
                    print(1,file=answer)
                    continue
                begin=active.pos
                for t in tokens(tok,prompt,begin!=0):
                    pred=push(t)
                out=[]
                while len(out)<16 and pred not in (EOS,IM_END):
                    out.append(pred)
                    pred=push(pred)
                push(IM_END)
                result={"input":prompt,"text":b"".join(pieces.get(t,b"") for t in out).decode("utf-8","replace"),
                        "ids":out,"reset":pending_reset,"start_pos":begin,"end_pos":active.pos,
                        "state_sha256":hashlib.sha256(json.dumps(state_bytes(active),sort_keys=True).encode()).hexdigest()}
                pending_reset=False
                turns.append(result)
                print(json.dumps(result,ensure_ascii=False),flush=True)
            assert request.readline()==""
        assert proc.wait(timeout=15)==0
        collector.join(timeout=5)
    wire=data[0].decode("utf-8")
    bodies=[s.removeprefix("user> \n") for s in re.findall(r"user> \n(.*?)\nprefill ",wire,re.S)]
    assert bodies==[t["text"] for t in turns],(bodies,turns)
    if a.model=="0.8B":
        assert max(x["end_pos"] for x in turns)>=160 and 160 in anchors
    a.output.write_text(json.dumps({"model":a.model,"context":a.ctx,"starts":starts,
                       "golden_positions":golden_verified,"compact_anchor_positions":anchors,
                       "turns":turns},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    a.output.with_suffix(".wire").write_text(wire,encoding="utf-8")
    tok.close()
    assert storage


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=("0.8B","2B"),required=True)
    p.add_argument("--mode",choices=("single","dual"),default="single")
    p.add_argument("--ctx",type=int,required=True)
    p.add_argument("--gold-trace",type=Path)
    for arg in ("source","weights","native","wave","wimage","golden","host","program","cli","tokenizer","layout","output"):
        p.add_argument("--"+arg,required=True,type=Path)
    evaluate(p.parse_args())
