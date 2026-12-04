"""Lower C36's Wave2 inference graph to the native Gen2.2 VC interface."""
import argparse
import json
from pathlib import Path
import struct

from tools.c30.schedule import transfer
from tools.c32.g64_tile import CFG, WEIGHT
from tools.c33.quant_case import QUANT
from tools.c34.delta import DeltaLayer
from tools.c34.layers import data
from tools.c35.cached_layer import CachedLayer
from tools.c36.build import save_stage
from tools.c36.graph import StageGraph
from tools.c36.pool import Pool
from tools.c37.abi import Entry, i2f, link_pages, quant_descriptor
from tools.vc_asm import assemble

I2F_MACRO = struct.pack("<5I",0x50000100,0x10000000,i2f(0,0),0x20000000,0x60000000)+bytes(4)


class Graph(StageGraph):
    def __init__(self, raw, pool, pc, batch):
        super().__init__(raw,pool,pc)
        self.batch = batch
        self.quant_groups = 0
        self.quant_jobs = 0
        self.pcs["wide"] = self.pcs["cast"]

    def vc_word(self, pc, n, local, shift, outer=0, *, mailbox=None):
        return Entry(pc//512,pc%512).descriptor(local,n,shift,outer,mailbox=mailbox)

    def publish(self, pc, local, *, mailbox):
        self.issue(4,self.vc_word(pc,1,local,0,mailbox=mailbox))

    def stepped(self, count, stride, first, second, queue, compute):
        start=len(self.records)
        super().stepped(count,stride,first,second,queue,compute)
        if queue==4 and hasattr(self,"history_views"):
            addr=(first&((1<<48)-1))-0x800000000
            if addr in self.history_views:
                self.position_runs.add(start)

    def weight_load(self,name,addr,pitch,groups):
        if pitch<=65536:
            return super().weight_load(name,addr,pitch,groups)
        return transfer(name,0,addr,WEIGHT,1152,groups,1152,1152).descriptor

    def quant(self, values, storage, unused_pc):
        if len(values)%64:
            raise ValueError("input is not a whole G64 vector")
        groups=len(values)//64
        self.quant_groups+=groups
        self.quant_jobs+=1 if self.batch else groups
        if self.batch:
            self.issue(4,quant_descriptor(storage,QUANT,CFG+128,groups))
        else:
            for i in range(groups):
                self.issue(4,quant_descriptor(storage+i*256,QUANT+i*512,CFG+128+i*192,1))
        self.sync(16)
        return QUANT


def routines(layer):
    """Project legacy operator bodies, dropping software casts and packing."""
    spans=sorted((offset,name) for name,offset in layer.pc.items())
    result={}
    for (start,name),(end,_) in zip(spans,spans[1:]+[(len(layer.code)//4,None)]):
        if name not in {"quant","cast","wide"}:
            result[name]=layer.code[start*4:end*4]
    result["cast"]=I2F_MACRO
    return result


def build(args):
    pool=Pool(args.weights.stat().st_size,128)
    if args.history is None:
        layer=DeltaLayer(args.table,args.weights,args.capture,args.native,args.wave,layer=args.layer)
    else:
        layer=CachedLayer(args.table,args.weights,args.capture,args.native,args.history,layer=args.layer)
    source=routines(layer)
    vc, entries=link_pages((source,{}))
    vc=vc[:sum(map(len,source.values()))]
    layer.pc={name:e.pc for name,e in entries.items()}
    layer.pc["quant"]=0
    graph=layer.g=Graph(layer.g.raw,pool,layer.pc,args.batch)
    layer.aperture=graph.aperture
    initial=graph.external(data(layer.x["layer_input"]))
    args.out.mkdir()
    if args.history is None:
        hidden,conv,dn=layer.run_layer(initial)
        fields=dict(conv=(conv,pool.conv(1,0),pool.conv_bytes),dn=(dn,pool.dn(1,0),pool.dn_bytes))
    else:
        hidden,kv=layer.run_layer(initial)
        fields=dict(kv=(kv,pool.kv(0,layer.ctx-1),1088))
    fact=save_stage(args.out,args.layer,args.npc,graph,vc,pool,hidden=hidden,**fields)
    fact.update(path=f"{args.layer:02d}",quant_groups=graph.quant_groups,quant_jobs=graph.quant_jobs,
                weights_bytes=pool.weights,pool_bytes=pool.peak,
                revision="P3-M2 batch" if args.batch else "P3-M1 singleton")
    (args.out/"case.json").write_text(json.dumps(fact,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for item in ("table","weights","capture","native","wave","npc","out"):
        p.add_argument(item,type=Path)
    p.add_argument("--history",type=Path)
    p.add_argument("--layer",type=int,default=0)
    p.add_argument("--batch",action="store_true")
    build(p.parse_args())
