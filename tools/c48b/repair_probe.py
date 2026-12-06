"""Generate canonical packed-KV repair vectors with official Qwen weights."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from tools.c26.reference import PREFIX, State
from tools.c32.model import AuditedDense, Wave2
from tools.c34.kv import encode
from tools.c36.speculation import fork


def update(model, token, hidden, pos):
    p = "mtp.layers.0."
    a = model.norm("mtp.pre_fc_norm_embedding",model.w.embed(token))
    b = model.norm("mtp.pre_fc_norm_hidden",hidden)
    x = model.lin("mtp.fc",np.concatenate((a,b)))
    x = model.norm(p+"input_layernorm",x)
    p += "self_attn."
    key = model.lin(p+"k_proj",x).reshape(model.kvh,model.d)
    val = model.lin(p+"v_proj",x).reshape(model.kvh,model.d)
    key = model.rope(model.norm(p+"k_norm",key),pos)
    return encode((*key,*val))


def run(source, weights, lib, out):
    model = Wave2(AuditedDense(source,weights,lib/"native.so"),lib/"wave.so")
    tokens=(198,13,314)
    state=State()
    h,_=model.step(248044,state,False)
    draft=State()
    draft.pos=1
    out.mkdir(exist_ok=True)
    records=[]
    for token in tokens:
        native, material=update(model,token,h,draft.pos)
        shadow=fork(draft)
        model.draft(token,h,shadow,False)
        k,v=shadow.kv["mtp.layers.0.self_attn."][-1]
        logical=np.concatenate((k,v))
        # Native signed-byte zero has no sign bit. Normalise only zero before
        # comparison with the historical dequantized float cache.
        signed_zero=int(np.count_nonzero((logical==0)&np.signbit(logical)))
        logical[logical==0]=np.float32(0)
        assert material.tobytes()==logical.tobytes()
        path=out/f"pos-{draft.pos}.kv8"
        path.write_bytes(native)
        (out/f"pos-{draft.pos}.hidden.f32").write_bytes(h.tobytes())
        (out/f"pos-{draft.pos}.embedding.f32").write_bytes(model.w.embed(token).tobytes())
        records.append({"seq_pos":draft.pos,"history":draft.pos-1,"token":token,
                        "bytes":path.stat().st_size,"canonicalized_negative_zero":signed_zero,
                        "sha256":sha256(native).hexdigest()})
        draft=shadow
        h,_=model.step(token,state,False)
    (out/"golden.json").write_text(json.dumps(records,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("source","weights","lib","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    a=p.parse_args()
    run(a.source,a.weights,a.lib,a.out)
