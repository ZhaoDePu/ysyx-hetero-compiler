"""Replay a live Layer 3 output into final RMSNorm and a full native head window."""
import argparse
from pathlib import Path

import numpy as np

from tools.c32.model import Wave2
from tools.c33.capture import RangedDense
from tools.c33.quant_case import fixture
from tools.c34.top1 import TAG, code, setup, winner
from tools.c35.cached_layer import CachedLayer
from tools.c35.head import geometry, project_window, reduction_base
from tools.c35.records import ReplayGraph


def build(table, weights, capture, native, wave2, checkpoint, packed_kv, obj, out):
    layer = CachedLayer(table,weights,capture,native,packed_kv)
    directory = table.read_bytes()
    start,_,hidden,pitch,spans = geometry(directory)
    lo,hi = spans[0]
    with weights.open("rb") as stream:
        prefix = stream.read(start+hi//32*pitch)
    g = layer.g = ReplayGraph(layer.g.raw,0x6000000)
    g.external(prefix)
    final,kv = layer.run_layer()
    oracle = Wave2(RangedDense(checkpoint,weights,native),wave2)
    gamma = oracle.w.auxiliary("model.language_model.norm.weight")+1
    n = np.ascontiguousarray(oracle.normalize(layer.x["layer_out"],gamma),"<f4")
    a = layer.norm_quant(final,gamma,n)
    y, logits = project_window(g,prefix,n,a,start,pitch,lo,hi,layer.pc["cast"],None)
    begin = reduction_base(hidden//64)
    extent = (hi-lo)*4
    tags = g.external((TAG-np.arange(lo,hi,dtype="<u4")).tobytes())
    top,merge=code()
    entry = len(layer.code)//4
    ucode = layer.code + top[:4*merge]
    if len(ucode)>2048 or n.shape!=(hidden,):
        raise ValueError("invalid live-head VC image or activation size")
    setup(g,extent,begin)
    for pos in range(0,extent,65536):
        nbytes = min(65536,extent-pos)
        g.tma(0,logits+pos,begin+pos,nbytes)
        g.tma(1,tags+pos,begin+extent+pos,nbytes)
    g.sync(3)
    g.vc(entry,len(y)//512,begin,12,5)
    g.sync(16)
    best = winner(g,y,lo,extent,begin)
    fixture(out,g.image(obj,directory),ucode,bytes(g.init),bytes(g.gold),g.counts,
            output_offset=g.result,mailbox=bytes(g.mail),ctx=layer.ctx,
            scope="complete Layer 3 → live final RMSNorm → complete 65,536-token LM Head window",
            top1=best,vocab=hi-lo,projection_ddr=logits,projection_bytes=y.nbytes,
            layer3_final_ddr=final,kv_ddr=kv)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("table","weights","capture","native","wave2","checkpoint","packed_kv","obj","out"):
        p.add_argument(name,type=Path)
    build(**vars(p.parse_args()))


if __name__=="__main__":
    main()
