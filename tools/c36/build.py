"""Build bounded native C31L stages, with a separate Wave2 verification payload."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import struct
import tempfile

import numpy as np

from tools.c26.reference import State
from tools.c31.layer_table import HEADER, LAYER, WINDOW
from tools.c31.layers import ROOT
from tools.c32.cast import program as cast
from tools.c32.eval import SEEDS
from tools.c33.capture import RangedDense
from tools.c33.quant import program as g64
from tools.c34.capture import LayerCapture
from tools.c34.delta import DeltaLayer
from tools.c34.kv import encode
from tools.c34.layers import data
from tools.c34.top1 import TAG, code as reduction, setup, winner
from tools.c35.cached_layer import CachedLayer
from tools.c35.head import geometry, project_window, reduction_base
from tools.c35 import history
from tools.c36.graph import StageGraph
from tools.c36.pool import HIGH_SIZE, INLINE_HISTORY, KV, KV_CHUNK, Pool
from tools.vc_asm import assemble

MAGIC = int.from_bytes(b"C36P","little")


def save_stage(root, index, obj, graph, code, pool, *, hidden=0,
               conv=(0,0,0), dn=(0,0,0), kv=(0,0,0), top=0, table=b"", name=None):
    p=root/(name if name is not None else f"{index:02d}")
    p.mkdir()
    npc=graph.image(obj,table)
    if len(npc)>16384 or firmware_bytes(code)>2048 or graph.counts[5] or graph.counts[6]:
        raise ValueError("stage exceeds firmware capacity or uses SC/NET")
    writes=len(graph.gold)
    meta=[index,pool.constants,len(graph.init),pool.scratch,writes,hidden,*conv,*dn,*kv,top,
          *(graph.counts[i] for i in range(7))]
    for name, payload in (("npc",npc),("vc",code),("static",graph.init),
                          ("gold",graph.gold),("mail",graph.mail),("meta",struct.pack("<23I",*meta))):
        (p/f"{name}.bin").write_bytes(payload)
    return dict(index=index,npc_bytes=len(npc),vc_bytes=len(code),constant_bytes=len(graph.init),
                expected_bytes=writes,oracle_projections=graph.stages,wide_cast=graph.wide)


def firmware_bytes(blob):
    if len(blob)%4:
        raise ValueError("partial VC instruction")
    return len(blob)


def prepare_history(root, index, pool, layer, obj):
    """Stream old native records through reusable 15-token decode stages."""
    pieces=[]
    code=bytearray()
    pcs={}
    for name,program in history.microcode().items():
        pcs[name]=len(code)//4
        code.extend(program)
    previous=layer.ctx-1
    for part,start in enumerate(range(0,previous,KV_CHUNK)):
        count=min(KV_CHUNK,previous-start)
        original=layer.past[start*KV:(start+count)*KV]
        graph=StageGraph(None,pool,pcs)
        targets=[]
        for h in range(4):
            got=history.unpack_head(graph,pcs,layer.history_source+start*KV,original,h)
            targets.extend((got,pool.view(h,start),count*1024))
        name=f"{index:02d}-kv{part:02d}"
        fact=save_stage(root,index,obj,graph,bytes(code),pool,name=name)
        (root/name/"view.bin").write_bytes(struct.pack("<12I",*targets))
        pieces.append(fact)
    layer.decoded_history=[pool.view(h,0) for h in range(4)]
    return pieces


def head(graph, normalized, weight, offset, pitch, spans, pcs, *, on_window=None):
    g=graph
    end=offset+spans[-1][1]//32*pitch
    with weight.open("rb") as f:
        prefix=f.read(end)
    if len(prefix)!=end:
        raise ValueError("truncated native tied weights")
    norm=pcs["live_norm"]
    wins=[]
    base=reduction_base(len(normalized)//64)
    slot=WINDOW*4
    setup(g,slot,base)
    values=[]
    for lo,hi in spans:
        logits, loc=project_window(g,prefix,normalized,norm,offset,pitch,lo,hi,pcs["fast"],pcs["wide"])
        ids=g.external((TAG-np.arange(lo,hi,dtype="<u4")).tobytes())
        for i in range(0,logits.nbytes,65536):
            size=min(65536,logits.nbytes-i)
            g.tma(0,loc+i,base+i,size)
            g.tma(1,ids+i,base+slot+i,size)
        g.sync(3)
        g.vc(pcs["top"],len(logits)//512,base,12,5)
        g.sync(16)
        result=winner(g,logits,lo,slot,base)
        if on_window is not None:
            on_window(g,result)
        wins.append(result)
        values.append(logits)
    setup(g,256,base)
    for i,item in enumerate(wins):
        g.tma(0,item["score"],base+i*64,64)
        g.tma(1,item["tag"],base+256+i*64,64)
    g.sync(3)
    g.vc(pcs["merge"],len(wins),base,2)
    g.sync(16)
    return winner(g,np.concatenate(values),0,256,base)


def build(source, weights, table, native, wave2, obj, out, tokens):
    model=LayerCapture(RangedDense(source,weights,native),wave2,capture_layers=tuple(range(24)))
    directory=table.read_bytes()
    header=HEADER.unpack_from(directory)
    off=header[3]
    rows=[LAYER.unpack_from(directory,off+i*LAYER.size) for i in range(24)]
    if [r[0] for r in rows]!=list(range(24)) or sum(r[1]==0 for r in rows)!=18 or sum(r[1]==1 for r in rows)!=6:
        raise ValueError("C31L stage order or kind count does not match the 24-layer 0.8B decoder")
    embed_off,_,width,pitch,spans=geometry(directory)
    if width!=1024:
        raise ValueError("C36 staged candidate currently supports 0.8B layer geometry")
    pool=Pool(weights.stat().st_size,128)
    out.mkdir()
    (out/"C31L.bin").write_bytes(directory)
    (out/"plan.bin").write_bytes(struct.pack("<10I",MAGIC,pool.weights,pool.peak,pool.hidden,
                               pool.hidden_bytes,embed_off,tokens,SEEDS[0],pool.constants,pool.scratch))
    state=State()
    sequence=[]
    raw_cache=[b""]*6
    head_gamma=np.ascontiguousarray(model.w.auxiliary("model.language_model.norm.weight")+1,"<f4")
    seed=SEEDS[0]
    for pos in range(tokens):
        trace={}
        steps=out/f"token{pos:03d}"
        steps.mkdir()
        model.step(seed,state,capture=trace)
        facts=[]
        with tempfile.TemporaryDirectory(dir=out) as scratch:
            p=Path(scratch)
            for i,row in enumerate(rows):
                rec=trace[i]
                snap=p/"capture.npz"
                np.savez(snap,**rec)
                is_dn=row[1]==0
                slot=row[6]
                if is_dn:
                    layer=DeltaLayer(table,weights,snap,native,wave2,layer=i)
                    layer.aperture=HIGH_SIZE
                    layer.conv_source=pool.conv(pos%2,slot)
                    layer.state_source=pool.dn(pos%2,slot)
                    layer.pc["wide"]=len(layer.code)//4
                    layer.code+=cast("wide")[0]
                else:
                    v=rec[f"weight:model.language_model.layers.{i}.self_attn.v_proj"].reshape(2,256)
                    packed,decoded=encode(np.concatenate((rec["rope_k"],v)))
                    if not np.array_equal(decoded,np.concatenate((rec["key"],rec["value"]))):
                        raise ValueError("native KV8 capture drift")
                    cache=p/"packed-kv.bin"
                    cache.write_bytes(raw_cache[slot]+packed)
                    raw_cache[slot]+=packed
                    layer=CachedLayer(table,weights,snap,native,cache,layer=i)
                    layer.history_source=pool.kv(slot,0)
                    if pos>INLINE_HISTORY:
                        preprocessing=prepare_history(steps,i,pool,layer,obj)
                graph=layer.g=StageGraph(layer.g.raw,pool,layer.pc,
                    wide_projection="linear_attn.in_proj_qkv" if i==4 else None)
                if is_dn:
                    hidden,conv,dn=layer.run_layer(pool.hidden)
                    fact=save_stage(steps,i,obj,graph,layer.code,pool,hidden=hidden,
                        conv=(conv,pool.conv(1-pos%2,slot),pool.conv_bytes),
                        dn=(dn,pool.dn(1-pos%2,slot),pool.dn_bytes))
                else:
                    hidden,kv=layer.run_layer(pool.hidden)
                    fact=save_stage(steps,i,obj,graph,layer.code,pool,hidden=hidden,
                                    kv=(kv,pool.kv(slot,pos),KV))
                if not is_dn and pos>INLINE_HISTORY:
                    fact["history_stages"]=preprocessing
                facts.append(fact)
            # Final RMSNorm consumes the live L23 hidden. Quantization and
            # projection results come from the Tile. The C99 snapshot is only the oracle.
            x=trace[23]["layer_out"]
            normed=np.ascontiguousarray(model.normalize(x,head_gamma),"<f4")
            normal=assemble((ROOT/"tools/c31/rms.vcs").read_text())[0]
            quant=g64()
            fast=cast("fast")[0]
            wide=cast("wide")[0]
            top,merge=reduction()
            pcs=dict(norm=0,quant=len(normal)//4,fast=(len(normal)+len(quant))//4)
            pcs["wide"]=pcs["fast"]+len(fast)//4
            pcs["top"]=pcs["wide"]+len(wide)//4
            pcs["merge"]=pcs["top"]+merge
            layer.pc=pcs
            graph=layer.g=StageGraph(layer.g.raw,pool,pcs)
            pcs["live_norm"]=layer.norm_quant(pool.hidden,head_gamma,normed)
            best=head(graph,normed,weights,embed_off,pitch,spans,pcs)
            facts.append(save_stage(steps,24,obj,graph,normal+quant+fast+wide+top,pool,
                                    top=best["pair_ddr"],table=directory))
        sequence.append(dict(position=pos,input_id=seed,token_id=best["index"],stages=facts))
        seed=best["index"]
    (out/"plan.json").write_text(json.dumps(
      dict(schema="C36P",weights_bytes=pool.weights,pool_bytes=pool.peak,context_capacity=128,
           oracle_binary_files_are_not_runner_inputs=True,tokens=sequence),indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","weights","table","native","wave2","obj","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--tokens",type=int,default=1,choices=range(1,129))
    build(**vars(p.parse_args()))

if __name__=="__main__":
    main()
