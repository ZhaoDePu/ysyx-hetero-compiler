"""Real model prefix checkpoints and independently replayed speculative rejects."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from tools.c26.reference import PREFIX, State
from tools.c28.decode_gold import state_bytes
from tools.c32.model import AuditedDense, Wave2
from tools.c36.speculation import fork


def observation(hidden, scores, state):
    return {"next":int(scores.argmax()),"hidden_sha256":sha256(hidden.tobytes()).hexdigest(),
            "logits_sha256":sha256(scores.tobytes()).hexdigest(),"state":state_bytes(state)}


def run(a):
    a.out.mkdir()
    model=Wave2(AuditedDense(a.source,a.weights,a.lib/"native.so"),a.lib/"wave.so")
    active=State()
    hidden,logits=model.step(248045,active)
    before=observation(hidden,logits,active)
    cursor=fork(active)
    canonical=[]
    states=[]
    tokens=[]
    for _ in range(4):
        t=int(logits.argmax())
        hidden,logits=model.step(t,cursor)
        tokens.append(t)
        canonical.append(observation(hidden,logits,cursor))
        states.append(fork(cursor))

    fixtures=[]
    for m in (2,3,4):
        for keep in range(1,m+1):
            inputs=list(tokens[:m])
            if keep<m:
                inputs[keep]=(inputs[keep]+1)%248320
            pending=fork(active)
            for i,t in enumerate(inputs):
                h,s=model.step(t,pending)
                if i<keep:
                    assert observation(h,s,pending)==canonical[i]
            assert state_bytes(active)==before["state"]
            assert keep==m or canonical[keep-1]["next"]!=inputs[keep]
            fixtures.append(dict(m=m,prefix=keep,inputs=inputs,published_next=canonical[keep-1]["next"],
                                 state_matches=True))
    for i,state in enumerate(states,1):
        hist,dn=state.linear[f"{PREFIX}layers.0.linear_attn."]
        conv=np.ascontiguousarray(hist[:64].T,"<f4")
        recur=np.ascontiguousarray(dn[0,:,0],"<f4")
        kv=np.ascontiguousarray(state.kv[f"{PREFIX}layers.3.self_attn."][-1],"<f4")
        for name,value in (("l0-conv-first64",conv),("l0-dn-head0-row0",recur),("l3-kv-dequant",kv)):
            value.tofile(a.out/f"p{i}-{name}.bin")
    a.out.joinpath("true-prefix.json").write_text(json.dumps(dict(prefill_id=248045,initial=before,
       serial_tokens=tokens,checkpoints=canonical,batches=fixtures,
       witnesses="L0 state rows and the dequantized L3 KV view; raw GQA KV elsewhere in the fixture"),
       indent=2)+"\n")
    print("PASS all nine M=2/3/4 prefixes on real weights; active state unchanged by rejected suffix")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("source","weights","lib","out"):
        p.add_argument("--"+n,type=Path,required=True)
    run(p.parse_args())
