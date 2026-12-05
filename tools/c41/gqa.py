"""Fold a canonical chronological GQA repeat into one native RV32E template."""
import json
from pathlib import Path

from tools.c38.schedule import decode,encode
from tools.c37.recipe import Part, symbol


def rewrite(attn):
    result=[]
    seen=[]
    i=0
    while i<len(attn):
        record=attn[i]
        if record.kind!=138:
            result.append(record)
            i+=1
            continue
        h=len(seen)//4
        expected=[
            Part(138,(1,1024)),
            Part(128,(symbol(24+h,0),0,0x04000000,0x3d8,0,0,0,0)),
            Part(129,(symbol(26+h,0),0,0x08000000,0x3d8,0,0,0,0)),
            Part(132,(0xfffc20d9,0x04600003,8,0,0,0,0,0)),
        ]
        if h>1 or attn[i:i+4]!=expected:
            raise ValueError("GQA loop is incompatible with the native short descriptor")
        result.append(Part(140,(h,)))
        seen.append(h)
        i+=len(expected)
    if seen!=[0]*4+[1]*4:
        raise ValueError("expected four queries per native KV head")
    return result


def enable(case: Path):
    path=case/"case.json"
    data=json.loads(path.read_bytes())
    if not data.get("cached_history"):
        raise ValueError("short GQA template requires private context views")
    names=("dn","attn","head","history")
    shared=(case/"dictionary.bin").read_bytes()
    recipes=[decode(shared,(case/f"{n}.recipe").read_bytes()) for n in names]
    recipes[1]=rewrite(recipes[1])
    dictionary,encoded=encode(recipes)
    for name,blob in zip(names,encoded,strict=True):
        (case/f"{name}.recipe").write_bytes(blob)
    (case/"dictionary.bin").write_bytes(dictionary)
    data.update(fast_gqa=True,recipes=list(map(len,encoded)),dict_bytes=len(dictionary))
    path.write_text(json.dumps(data,indent=2)+"\n")
