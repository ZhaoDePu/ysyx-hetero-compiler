"""Build reusable Gen2.2 command recipes from the native 0.8B decode geometry."""
import argparse
import json
from pathlib import Path
import struct
import tempfile

import numpy as np

from tools.c26.reference import State
from tools.c31.layer_table import HEADER, LAYER
from tools.c33.capture import RangedDense
from tools.c34.capture import LayerCapture
from tools.c34.delta import DeltaLayer
from tools.c34.kv import encode as encode_kv
from tools.c34.layers import data, asm, fp, LIVE
from tools.c34.top1 import code as top1
from tools.c35.cached_layer import CachedLayer
from tools.c35.head import geometry
from tools.c35 import history
from tools.c36.build import head
from tools.c36.pool import Pool, LOW_LIMIT, KV
from tools.c37.abi import link_pages
from tools.c37.native import Graph, routines
from tools.c37.recipe import encode, rows

MIB=1 << 20
SEED=248045
HISTORY_CONST=MIB-65536
PUBLISH=0x17400
RANK=asm("mail_rank",("LOAD s0 1","LOAD s1 2","LOAD s2 3","TOPK v0 s0 s1 s2 0",
                     "TOPK v0 s0 s1 s2 1","CONST s1 0","TOPK v0 s0 s1 s2 2","STORE v0 0"))
ID=asm("mail_id",("LOAD v0 1","LOAD s0 2","MASK s0 0",
                 "EXEC s1 v0 s0 s0 8 0 0","MASK s0 1","STORE s1 0"))


class Layout(Pool):
    constant_mib=25

    @property
    def scratch(self):
        return self.constants+self.constant_mib*MIB

    @property
    def second_hidden(self):
        return self.scratch+4*MIB

    @property
    def peak(self):
        return self.second_hidden+self.hidden_bytes


class ContextLayout(Layout):
    constant_mib=26


class WideResidualAndFFN:
    def residual(self, original, addend, expected):
        n=expected.nbytes
        g=self.g
        g.tma(0,original,LIVE,n)
        g.tma(1,addend,LIVE+n,n)
        g.sync(3)
        g.vc(self.pc["residual"],n//64,LIVE,(n//64).bit_length()-1)
        g.sync(16)
        dst=g.output(data(expected))
        g.tma(2,dst,LIVE+n*2,n)
        g.sync(4)
        return dst

    def ffn(self, weights, resid):
        norm=self.x["ffn_normalized"]
        quant=self.norm_quant(resid,self.x["post_attn_gamma"],norm)
        gate=self.projection(weights,self.mlp_index,"mlp.gate_proj",norm,quant)
        up=self.projection(weights,self.mlp_index+1,"mlp.up_proj",norm,quant)
        g=self.g
        product=self.x["swiglu_product"]
        n=product.nbytes
        stride=1<<(n-1).bit_length()
        g.tma(0,gate,LIVE,n)
        g.tma(1,up,LIVE+stride,n)
        g.sync(3)
        for offset in range(0,n,12*1024):
            g.vc(self.pc["swiglu"],min(12*1024,n-offset)//64,LIVE+offset,
                 (stride//64).bit_length()-1)
        g.sync(16)
        down_a=g.quant(fp(product),LIVE+2*stride,self.pc["quant"])
        down=self.projection(weights,self.mlp_index+2,"mlp.down_proj",product,down_a)
        return self.residual(resid,down,self.x["layer_out"])


class WideDN(WideResidualAndFFN,DeltaLayer):
    pass


class WideAttention(WideResidualAndFFN,CachedLayer):
    pass


def bind_range(ranges):
    def bind(start,size):
        for key,lo,byte_count in ranges:
            if lo<=start and start+size<=lo+byte_count:
                return key,start-lo
        raise ValueError(f"unbound DDR descriptor interval {start:#x}+{size:#x}")
    return bind


def one_layer(pool, layer, i, kind, slot, pc, *, context_ready=False, theta=0, sample=None):
    layer.pc={k:v for k,v in pc.items() if k in layer.pc}
    layer.pc["quant"]=0
    layer.aperture=layer.g.aperture=0x60000000
    graph=layer.g=Graph(layer.g.raw,pool,layer.pc,True)
    if kind==0:
        layer.conv_source=pool.conv(0,slot)
        layer.state_source=pool.dn(0,slot)
        hidden,conv,dn=layer.run_layer(pool.hidden)
        fixed=[(4,layer.state_source,pool.dn_bytes),(5,layer.conv_source,pool.conv_bytes),
               (6,dn,pool.dn_bytes),(7,conv,pool.conv_bytes)]
        outputs={"conv":[conv,pool.conv_bytes],"dn":[dn,pool.dn_bytes]}
    else:
        layer.history_source=pool.kv(slot,0)
        if context_ready:
            graph.history_views=tuple(pool.view(h,0) for h in range(4))
            graph.position_runs=set()
            layer.decoded_history=graph.history_views
            layer.theta_source=theta
            layer.past=sample
            layer.ctx=2
        hidden,kv=layer.run_layer(pool.hidden)
        fixed=[(9,kv,KV)]
        if context_ready:
            fixed.extend((24+h,view,128*1024) for h,view in enumerate(graph.history_views))
            fixed.append((28,theta,128))
        outputs={"kv":[kv,KV]}
    if len(graph.init)>MIB:
        raise ValueError(f"L{i} constants exceed its fixed pool slot")
    fixed.extend(((3,hidden,pool.hidden_bytes),(2,pool.hidden,pool.hidden_bytes),
                  (0,pool.constants,MIB),(1,pool.scratch,3*MIB)))
    fixed.extend((10+j,r[0],r[1]) for j,r in enumerate(layer.rows))
    return graph,rows(graph,bind_range(fixed)),dict(hidden=[hidden,pool.hidden_bytes],**outputs)


def history_recipe(pool,pc,sample):
    g2=Graph(None,pool,pc,True)
    g2.init.extend(bytes(HISTORY_CONST))
    bins=[]
    for h in range(4):
        offset=history.unpack_head(g2,g2.pcs,pool.kv(0,0),sample,h)
        bins.append((20+h,offset,1024))
    fixed=bins+[(8,pool.kv(0,0),1088),(0,pool.constants,MIB),
                (1,pool.scratch,3*MIB)]
    if len(g2.init)>MIB:
        raise ValueError("history recipe exceeds its fixed arena")
    return rows(g2,bind_range(fixed)),bytes(g2.init[HISTORY_CONST:])


def build(args):
    blob=args.table.read_bytes()
    hen=HEADER.unpack_from(blob)
    embed,embed_size,width,pitch,spans=geometry(blob)
    if width not in (1024,2048):
        raise ValueError("unsupported model hidden geometry")
    dn_class,attn_class=((DeltaLayer,CachedLayer) if width==1024 else (WideDN,WideAttention))
    records=[LAYER.unpack_from(blob,hen[3]+i*LAYER.size) for i in range(24)]
    if len(records)!=24 or sum(row[1]==1 for row in records)!=6:
        raise ValueError("expected the 18 DN / 6 Attention arrangement")
    pool_type=ContextLayout if args.context_ready else Layout
    pool=pool_type(args.weights.stat().st_size,128,width*4)
    if pool.peak>(LOW_LIMIT if width==1024 else 1280*MIB):
        raise ValueError("model and all per-layer constants do not fit")
    out=args.out
    model=LayerCapture(RangedDense(args.source,args.weights,args.native),args.wave,
                       capture_layers=tuple(range(24)))
    trace={}
    state=State()
    current=args.seed
    raw_history={i:bytearray() for i,row in enumerate(records) if row[1]}
    for _ in range(args.position):
        prefix={}
        model.step(current,state,capture=prefix)
        for i,cache in raw_history.items():
            key=f"model.language_model.layers.{i}.self_attn.v_proj"
            source=np.concatenate((prefix[i]["rope_k"],prefix[i]["weight:"+key].reshape(2,256)))
            cache.extend(encode_kv(source)[0])
        prev=model.norm("model.language_model.norm",prefix[23]["layer_out"])
        current=int(np.argmax(model.lin("model.language_model.embed_tokens",prev)))
    model.step(current,state,capture=trace)
    out.mkdir()
    streams={}
    ro_data=bytearray(pool.constant_mib*MIB)
    theta=pool.constants+25*MIB
    if args.context_ready:
        for pos in range(128):
            trig=(model.inv*pos).astype(np.float64)
            trig=np.where(np.abs(trig)>np.pi,(trig+np.pi)%(2*np.pi)-np.pi,trig)
            raw=data(trig)
            if len(raw)!=128:
                raise ValueError("unexpected per-token RoPE table size")
            ro_data[25*MIB+pos*128:25*MIB+(pos+1)*128]=raw
    gold=[]
    with tempfile.TemporaryDirectory(dir=out) as work:
        work=Path(work)
        for i, row in enumerate(records):
            snap=work/"snap.npz"
            np.savez(snap,**trace[i])
            kind,slot=row[1],row[6]
            if kind==0:
                layer=dn_class(args.table,args.weights,snap,args.native,args.wave,layer=i)
            else:
                key=f"model.language_model.layers.{i}.self_attn.v_proj"
                arr=np.concatenate((trace[i]["rope_k"],trace[i]["weight:"+key].reshape(2,256)))
                cache=work/"kv8"
                packed,_=encode_kv(arr)
                cache.write_bytes(raw_history[i]+packed)
                layer=attn_class(args.table,args.weights,snap,args.native,cache,layer=i)
            if i==0:
                dn=routines(layer)
            if i==3:
                att=routines(layer)
                common=set(dn)&set(att)
                if any(dn[name]!=att[name] for name in common):
                    raise ValueError("shared VC routines differ by layer")
                reductions,merge=top1()
                finish=dict(top=reductions[:merge*4],merge=reductions[merge*4:],rank=RANK,token_id=ID)
                rom,entries=link_pages((dn,{**{k:v for k,v in att.items() if k not in common},**finish}))
                pc={k:v.pc+512*v.page for k,v in entries.items()}
                (out/"vc.bin").write_bytes(rom)
            if i<3:
                _,entries=link_pages((dn,{}))
                pc={k:v.pc for k,v in entries.items()}
            if kind and args.context_ready:
                if i==3:
                    history_ops,history_data=history_recipe(pool,pc,packed)
                sample=packed
                ro_data[i*MIB+HISTORY_CONST:i*MIB+HISTORY_CONST+len(history_data)]=history_data
            else:
                sample=None
            graph,recipe,fields=one_layer(pool,layer,i,kind,slot,pc,
                  context_ready=args.context_ready,theta=theta,sample=sample)
            if kind in streams and streams[kind]!=recipe:
                first=next((z for z,(u,v) in enumerate(zip(streams[kind],recipe)) if u!=v),-1)
                raise ValueError(f"L{i} differs from the shared layer recipe at record {first}")
            streams[kind]=recipe
            ro_data[i*MIB:i*MIB+len(graph.init)]=graph.init
            gold.append((fields,bytes(graph.gold)))
        norm=model.norm("model.language_model.norm",trace[23]["layer_out"])
        gamma=np.asarray(model.w.auxiliary("model.language_model.norm.weight")+1,dtype="<f4")
        layer.pc=pc
        pc["quant"]=0
        graph=layer.g=Graph(layer.g.raw,pool,pc,True)
        norm_panel=layer.norm_quant(pool.hidden,gamma,norm)
        pc["live_norm"]=norm_panel
        pc["fast"]=pc["wide"]=pc["cast"]
        # The rank instruction consumes only the header words. Keep this scratch
        # above the 0.8B head A panel, below the vocabulary work region.
        one=graph.external(struct.pack("<I",1).ljust(64,b"\0"))
        lane_one=graph.external(struct.pack("<I",2).ljust(64,b"\0"))

        def publish_rank(g,r):
            g.tma(0,r["score"],PUBLISH+64,64)
            g.tma(1,r["tag"],PUBLISH+128,64)
            g.tma(1,one,PUBLISH+192,64)
            g.sync(3)
            g.publish(pc["rank"],PUBLISH,mailbox="index")

        best=head(graph,norm,args.weights,embed,pitch,spans,pc,on_window=publish_rank)
        graph.tma(0,best["pair_ddr"],PUBLISH+64,64)
        graph.tma(1,lane_one,PUBLISH+128,64)
        graph.sync(3)
        graph.publish(pc["token_id"],PUBLISH,mailbox="word")
        graph.sync(16)
        token_result=graph.output(struct.pack("<I",best["index"]).ljust(64,b"\0"))
        graph.tma(2,token_result,PUBLISH,64)
        graph.sync(4)
        if len(graph.init)>MIB:
            raise ValueError("vocab constants exceed their fixed slot")
        ranges=[(2,pool.hidden,pool.hidden_bytes),(0,pool.constants,MIB),(1,pool.scratch,3*MIB),
                (10,0,embed_size)]
        recipe=rows(graph,bind_range(ranges))
        ro_data[24*MIB:24*MIB+len(graph.init)]=graph.init
    dictionary,recipes=encode([streams[0],streams[1],recipe]+([history_ops] if args.context_ready else []))
    if args.context_ready:
        (out/"history.recipe").write_bytes(recipes[3])
    for name,payload in zip(("dn","attn","head"),recipes):
        (out/f"{name}.recipe").write_bytes(payload)
    (out/"constants.bin").write_bytes(ro_data)
    (out/"dictionary.bin").write_bytes(dictionary)
    (out/"C31L.bin").write_bytes(blob)
    (out/"input.bin").write_bytes(data(trace[0]["layer_input"]))
    for i,(facts,result) in enumerate(gold):
        for name,(address,n) in facts.items():
            offset=address-pool.scratch
            (out/f"L{i:02d}-{name}.gold").write_bytes(result[offset:offset+n])
    metadata=dict(source=("official Qwen3.5-0.8B" if width==1024 else "official Qwen3.5-2B"), seed=current, token=best["index"], position=args.position, context_ready=args.context_ready, theta=theta,
                  weights_bytes=pool.weights, cap_required=0x1f77,
                  recipes=[len(r) for r in recipes],dict_bytes=len(dictionary),
                  c31l_bytes=len(blob),vc_bytes=len(rom),weight_tied=embed,
                  tcm_reserved_stack=0, pool_bytes=pool.peak,context_capacity=128,
                  hidden=pool.hidden, second_hidden=pool.second_hidden, state=pool.state,
                  kv=pool.kv(0,0), constants=pool.constants, scratch=pool.scratch,
                  result=token_result, result_pair=best["pair_ddr"], start_count_target=1)
    (out/"case.json").write_text(json.dumps(metadata,indent=2)+"\n")
    (out/"board.bin").write_bytes(struct.pack("<9I",pool.weights,pool.peak,pool.constants,pool.hidden,
                   pool.second_hidden,pool.state,pool.kv(0,0),token_result,best["index"]))
    print(json.dumps(metadata))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("table","weights","source","native","wave","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--context-ready",action="store_true")
    p.add_argument("--position",type=int,choices=range(128),default=0)
    a=p.parse_args()
    if a.position and not a.context_ready:
        p.error("--position requires --context-ready")
    build(a)
