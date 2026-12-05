"""Capture independent Wave2-C99 inputs for selected hardware decode positions."""
import argparse
import json
from pathlib import Path
import shutil
import struct

import numpy as np

from tools.c26.reference import State
from tools.c33.capture import RangedDense
from tools.c34.capture import LayerCapture
from tools.c34.kv import encode
from tools.c35.history import decode
from tools.c37.model import SEED

DN = 1122304
KV = 1088
CTX = 128
PREFIX = "model.language_model.layers."


def do_trace(case, source, weights, native, wave, out, positions):
    model=LayerCapture(RangedDense(source,weights,native),wave,capture_layers=tuple(range(24)))
    state=State()
    token=SEED
    cache=np.zeros((6,CTX,KV),dtype=np.uint8)
    view=np.zeros((6,4,CTX,256),dtype="<f4")
    out.mkdir()
    for pos in range(max(positions)+1):
        dst=None
        if pos in positions:
            dst=out/f"pos{pos}"
            shutil.copytree(case,dst,ignore=shutil.ignore_patterns(
                "*.gold","*.elf","npc.bin","load.bin","tcm.json"))
            dn=bytearray()
            for l in range(24):
                if l%4==3:
                    continue
                conv,ssm=state.linear[f"{PREFIX}{l}.linear_attn."]
                dn.extend(ssm.astype("<f4",copy=False).tobytes())
                dn.extend(np.ascontiguousarray(conv.T,"<f4").tobytes())
            if len(dn)!=18*DN:
                raise ValueError("unexpected DeltaNet persistence shape")
            (dst/"dn-active.bin").write_bytes(dn)
            (dst/"kv-active.bin").write_bytes(cache.tobytes())
            # As after sequential launches: current native record has committed
            # but has yet to be imported into the decoded view by the next START.
            snapshot=view.copy()
            snapshot[:,:,pos-1:]=0
            (dst/"views-active.bin").write_bytes(snapshot.tobytes())
        trace={}
        model.step(token,state,capture=trace)
        result=int(np.argmax(model.lin("model.language_model.embed_tokens",
                                      model.norm("model.language_model.norm",trace[23]["layer_out"]))))
        if dst:
            params=bytearray((dst/"board.bin").read_bytes())
            struct.pack_into("<I",params,32,result)
            (dst/"board.bin").write_bytes(params)
            data=json.loads((dst/"case.json").read_bytes())
            data.update(seed=token,token=result,position=pos)
            (dst/"case.json").write_text(json.dumps(data,indent=2)+"\n")
            (dst/"input.bin").write_bytes(trace[0]["layer_input"].tobytes())
        for l,x in trace.items():
            gold={}
            if l%4==3:
                key=f"weight:{PREFIX}{l}.self_attn.v_proj"
                packed,_=encode(np.concatenate((x["rope_k"],x[key].reshape(2,256))))
                cache[l//4,pos]=np.frombuffer(packed,np.uint8)
                view[l//4,:,pos]=decode(packed)[0]
                gold["kv"]=packed
            elif dst:
                gold["dn"]=x["state_after"].astype("<f4",copy=False).tobytes()
                gold["conv"]=np.ascontiguousarray(x["conv"].T[1:],"<f4").tobytes()
            if dst:
                gold["hidden"]=x["layer_out"].astype("<f4",copy=False).tobytes()
                for name,payload in gold.items():
                    (dst/f"L{l:02d}-{name}.gold").write_bytes(payload)
        print(json.dumps(dict(position=pos,input=token,output=result)),flush=True)
        token=result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("case","source","weights","native","wave","out"):
        p.add_argument(field,type=Path)
    p.add_argument("positions",type=int,nargs="+",choices=range(1,128))
    do_trace(**vars(p.parse_args()))
