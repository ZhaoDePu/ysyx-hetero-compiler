"""Read pinned official safetensors and stream a text-only Gen2 weight image."""
import argparse
from collections import Counter
import json
from pathlib import Path
import mmap
import struct

import numpy as np
from tools.c11_qwen_export import Tensors, fp32, sha256
from tools.c25.model_pack import Writer


def assets(root):
    index=json.loads((root/"model.safetensors.index.json").read_text())["weight_map"]
    config=json.loads((root/"config.json").read_text())["text_config"]
    images={}
    for name in sorted(set(index.values())):
        with (root/name).open("rb") as stream:
            image=mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_READ)
        images[name]=Tensors(image)
    actual={k:n for n,t in images.items() for k in t.directory if k!="__metadata__"}
    if index!=actual:
        raise ValueError("safetensors keys do not agree with official index")
    return config,index,images


def category(name):
    if name.startswith("mtp."):
        return "mtp"
    if name.startswith("model.language_model."):
        return "text"
    if name.startswith("model.visual."):
        return "vision"
    raise ValueError(f"unclassified tensor {name}")


class BF16Rows:
    def __init__(self, tensor):
        self.tensor=tensor
        self.shape=tensor.shape

    def __getitem__(self,key):
        return fp32(self.tensor[key])


def build(root,out,fmt):
    config,index,images=assets(root)
    out.mkdir(parents=True,exist_ok=True)
    nbyte,counts=Counter(),Counter()
    records={}
    for name,file in sorted(index.items()):
        rec=images[file].directory[name]
        start,end=rec["data_offsets"]
        if not 0<=start<=end<=len(images[file].image)-images[file].base:
            raise ValueError("invalid tensor extent")
        typ=category(name)
        counts[typ]+=1
        nbyte[typ]+=end-start
        records[name]=dict(file=file,bytes=end-start,dtype=rec["dtype"],shape=rec["shape"],category=typ)
    (out/"tensors.json").write_text(json.dumps(records,indent=2)+"\n")
    (out/"inventory.json").write_text(json.dumps(dict(config=config,bytes=nbyte,counts=counts),indent=2)+"\n")
    group=64 if fmt==1 else 32
    temporary=out/f"f{fmt}.part"
    with temporary.open("wb") as target:
        target.write(struct.pack("<8s14I",b"VPKG2QW\0",1,group,config["num_hidden_layers"],
            config["hidden_size"],config["intermediate_size"],config["num_attention_heads"],
            config["num_key_value_heads"],config["head_dim"],config["vocab_size"],2048,fmt,24,4097,4295))
        writer=Writer(target,group,fmt)
        extras={}
        for name,rec in records.items():
            if rec["category"]=="vision":
                continue
            src=images[rec["file"]]
            if rec["dtype"]=="BF16":
                a=src.bf16(name,tuple(rec["shape"]))
                as_float=BF16Rows(a)
            elif rec["dtype"]=="F32":
                first,_=src.directory[name]["data_offsets"]
                a=np.frombuffer(src.image,"<f4",count=int(np.prod(rec["shape"])),offset=src.base+first).reshape(rec["shape"])
                as_float=a
            else:
                raise ValueError(f"unsupported dtype {rec['dtype']}")
            if a.ndim==2 and a.shape[1]%group==0:
                writer.matrix(name,as_float,4,np.ones(a.shape[1],np.float32))
            else:
                off=writer.align()
                raw=a.astype("<f4") if a.dtype.kind=="f" else fp32(a).astype("<f4",copy=False)
                target.write(raw.tobytes())
                extras[name]=dict(offset=off,shape=rec["shape"],end=target.tell())
            print(fmt,name,flush=True)
        writer.align()
    image=out/f"f{fmt}.vpack"
    temporary.replace(image)
    mat=writer.parts
    data={kind:sum(m["end"]-m["packed"] for k,m in mat.items() if category(k)==kind)
          +sum(m["end"]-m["offset"] for k,m in extras.items() if category(k)==kind)
          for kind in ("text","mtp")}
    (out/f"f{fmt}.json").write_text(json.dumps(dict(format=fmt,group=group,bytes=image.stat().st_size,
        sha256=sha256(image),matrices=mat,extras=extras,payload=data,calibration="uniform diagonal, no prompt fitting"),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("fmt",type=int,choices=(1,2))
    a=p.parse_args()
    build(a.root,a.out,a.fmt)
