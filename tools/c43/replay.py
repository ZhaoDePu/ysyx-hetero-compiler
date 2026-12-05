"""Verify C41 fingerprints and produce exact Final/LM Head inputs and outputs."""
import argparse
import json
from pathlib import Path

import numpy as np

from tools.c26.reference import PREFIX, State
from tools.c28.decode_gold import digest, state_bytes
from tools.c37.behavior import fib_test
from tools.c32.eval import decode, EOS
from tools.c32.model import AuditedDense, Wave2
from tools.c34.capture import LayerCapture
from tools.c42.replay import WImage
from tools.c42.wimage import HEAD


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("source","weights","native","wave","image","golden","history","out"):
        p.add_argument(field,type=Path)
    p.add_argument("--fib-prompt",type=Path)
    a=p.parse_args()
    steps=json.loads(a.history.read_bytes())["steps"]
    state=State()
    if a.fib_prompt:
        model=Wave2(AuditedDense(a.source,a.weights,a.native),a.wave)
        prompt=json.loads(a.fib_prompt.read_bytes())["frozen_prompt"]
        output=[]
        for gold in steps:
            pos=gold["position"]
            token=prompt[pos] if pos<len(prompt) else output[-1]
            if token!=gold["input"]:
                raise ValueError("Fibonacci autoregressive input drift")
            hidden,logits=model.step(token,state)
            if 0<=pos-len(prompt)+1<64:
                logits[list(EOS)]=-np.inf
            if (digest(hidden)!=gold["hidden_sha256"] or digest(logits)!=gold["logits_sha256"]
                or state_bytes(state)!=gold["state"]):
                raise ValueError(f"Fibonacci hidden, logits or state drift at {pos}")
            if int(logits.argmax())!=gold["token"]:
                raise ValueError(f"Fibonacci token drift at {pos}")
            if pos+1>=len(prompt):
                output.append(int(logits.argmax()))
        answer=decode(a.source,output)
        checks,scope=fib_test(answer)
        if len(checks)!=6 or any(x["actual"]!=x["expected"] for x in checks):
            raise ValueError("Fibonacci 6/6 gate")
        a.out.write_text(answer,encoding="utf-8")
        print(json.dumps({"teacher_steps":len(prompt),"generated":len(output),"scope":scope,"cases":checks}))
        return
    weights=WImage(a.source,a.weights,a.native,a.image,a.golden)
    model=LayerCapture(weights,a.wave,capture_layers=range(24))
    a.out.mkdir()
    token=steps[0]["input"]
    for gold in steps[:2]:
        pos=gold["position"]
        trace={}
        if gold["input"]!=token:
            raise ValueError("decode input drift")
        model.step(token,state,capture=trace)
        pre=trace[23]["layer_out"]
        hidden=model.norm(PREFIX+"norm",pre)
        raw=weights.tc(HEAD,hidden)[0]
        logits=raw.astype("<f4")*np.float32(2**-16)
        token=int(logits.argmax())
        if (digest(hidden)!=gold["hidden_sha256"] or digest(logits)!=gold["logits_sha256"]
            or state_bytes(state)!=gold["state"] or token!=gold["token"]
            or [digest(trace[i]["layer_out"]) for i in range(24)]!=gold["layers"]):
            raise ValueError(f"full model changed at position {pos}")
        np.savez_compressed(a.out/f"final-head-pos{pos}.npz",input=pre,norm_output=hidden,
                            gamma=np.asarray(weights.auxiliary(PREFIX+"norm.weight")+1,"<f4"),
                            logits=logits,logits_s32=raw)
        (a.out/f"all-layers-pos{pos}.json").write_text(json.dumps(gold,indent=2)+"\n")
        print(json.dumps({"pos":pos,"layers":24,"token":token,
                          "logits_bytes":logits.nbytes,"diff_bytes":0}),flush=True)


if __name__=="__main__":
    main()
