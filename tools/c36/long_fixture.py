"""Generate the 128-token attention diagnostic from actual Wave2 model state."""
import argparse
import json
from pathlib import Path
import struct

import numpy as np

from tools.c26.reference import State
from tools.c33.capture import RangedDense
from tools.c34.capture import LayerCapture
from tools.c34.kv import encode
from tools.c35.cached_layer import CachedLayer
from tools.c35.head import geometry
from tools.c36.build import MAGIC, prepare_history, save_stage
from tools.c36.graph import StageGraph
from tools.c36.pool import KV, Pool


def make(source,weights,table,native,wave,obj,out):
    text=("A tensor compiler places each projection on a tile, preserves the causal history, "
          "and waits for the last write before it publishes a token. ")
    spec=json.loads((source/"tokenizer.json").read_bytes())
    vocab=spec["model"]["vocab"]
    direct=[*range(33,127),*range(161,173),*range(174,256)]
    rest=[i for i in range(256) if i not in set(direct)]
    encoder={b:chr(c) for b,c in zip(direct+rest,direct+list(range(256,256+len(rest))))}
    ids=[vocab[encoder[b]] for b in text.encode("ascii")[:128]]
    assert len(ids)==128
    model=LayerCapture(RangedDense(source,weights,native),wave,capture_layers=(3,))
    state=State()
    packed=b""
    for token in ids:
        trace={}
        model.step(token,state,capture=trace)
        rec=trace[3]
        value=rec["weight:model.language_model.layers.3.self_attn.v_proj"].reshape(2,256)
        kv,_=encode(np.concatenate((rec["rope_k"],value)))
        packed+=kv
    pool=Pool(weights.stat().st_size,128)
    embed,_,_,_,_=geometry(table.read_bytes())
    out.mkdir()
    (out/"plan.bin").write_bytes(struct.pack("<10I",MAGIC,pool.weights,pool.peak,pool.hidden,
         pool.hidden_bytes,embed,128,ids[0],pool.constants,pool.scratch))
    (out/"C31L.bin").write_bytes(table.read_bytes())
    (out/"history.bin").write_bytes(packed[:-KV])
    (out/"cache-oracle.bin").write_bytes(packed)
    (out/"hidden.bin").write_bytes(np.ascontiguousarray(rec["layer_input"],"<f4").tobytes())
    (out/"probe.bin").write_bytes(struct.pack("<4I",127,3,pool.kv(0,0),len(packed)-KV))
    (out/"tokens.json").write_text(json.dumps(ids)+"\n")
    np.savez_compressed(out/"layer3.npz",**rec)
    steps=out/"token127"
    steps.mkdir()
    layer=CachedLayer(table,weights,out/"layer3.npz",native,out/"cache-oracle.bin")
    layer.history_source=pool.kv(0,0)
    parts=prepare_history(steps,3,pool,layer,obj)
    g=layer.g=StageGraph(layer.g.raw,pool,layer.pc)
    final,kv=layer.run_layer(pool.hidden)
    fact=save_stage(steps,3,obj,g,layer.code,pool,hidden=final,kv=(kv,pool.kv(0,127),KV))
    (out/"probe.json").write_text(json.dumps(dict(context=128,parts=parts,stage=fact),indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("source","weights","table","native","wave","obj","out"):
        p.add_argument(arg,type=Path)
    make(**vars(p.parse_args()))

if __name__=="__main__":
    main()
