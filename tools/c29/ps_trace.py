"""Live PS-relay simulation over official Qwen3.5 CPU execution and native VC records."""
import argparse
import ctypes as ct
import json
import math
from pathlib import Path
import struct
import time

import numpy as np

from tools.c26.reference import Model, State, Weight, PREFIX
from tools.c28.decode_gold import checked, digest, layer_plan, state_bytes


class Int8Weight(Weight):
    def __init__(self, root, pack, lib):
        super().__init__(root,pack,lib)
        self.lib.c29_project_i8.argtypes=[ct.c_void_p]*2+[ct.c_uint]*2+[ct.c_void_p]*2
        self.lib.c29_project_i8.restype=None
        self.lib.c29_embed_i8.argtypes=[ct.c_void_p]*2+[ct.c_uint]*3+[ct.c_void_p]
        self.lib.c29_embed_i8.restype=None

    def project(self,key,x):
        wp,sp,_,rows,cols,_,_=self.matrix(key)
        x=np.ascontiguousarray(x,dtype=np.float32)
        y=np.empty(rows,dtype=np.float32)
        self.lib.c29_project_i8(wp,sp,rows,cols,x.ctypes.data,y.ctypes.data)
        return y

    def embed(self,token):
        wp,sp,_,rows,cols,_,_=self.matrix(PREFIX+"embed_tokens.weight")
        y=np.empty(cols,dtype=np.float32)
        self.lib.c29_embed_i8(wp,sp,rows,cols,token,y.ctypes.data)
        return y


class Visible(ct.Structure):
    _fields_=[(s,ct.c_uint32) for s in ("epoch","dn_page","conv_page","kv_tail","draft_tail")]

    def values(self):
        return {name:getattr(self,name) for name,_ in self._fields_}


class Tx(ct.Structure):
    _fields_=[("before",Visible),("epoch",ct.c_uint32),("count",ct.c_uint32),
              ("pending",ct.c_uint64),("irq",ct.c_uint8),("failed",ct.c_uint8),("closed",ct.c_uint8)]


def candidates(logits):
    lines=bytearray(256)
    for w,lo in enumerate(range(0,248320,65536)):
        sub=logits[lo:lo+65536]
        valid=np.flatnonzero(~np.isnan(sub))
        if not len(valid):
            struct.pack_into("<IH",lines,w*64,0xff800000,65535)
        else:
            n=int(valid[np.argmax(sub[valid])])
            struct.pack_into("<fH",lines,w*64,float(sub[n]),n)
    return bytes(lines)


class Relay:
    def __init__(self,lib):
        self.lib=ct.CDLL(str(lib))
        self.lib.c29_top1.argtypes=[ct.c_char_p,ct.POINTER(ct.c_uint32),ct.POINTER(ct.c_uint32)]
        self.lib.c29_begin.argtypes=[ct.POINTER(Tx),ct.POINTER(Visible),ct.c_uint32,ct.c_uint,ct.c_uint]
        self.lib.c29_retire.argtypes=[ct.POINTER(Tx),ct.c_uint32,ct.c_uint,ct.c_int]
        self.lib.c29_irq.argtypes=[ct.POINTER(Tx),ct.c_uint32,ct.c_int]
        self.lib.c29_publish.argtypes=[ct.POINTER(Tx),ct.c_uint,ct.c_uint,ct.POINTER(Visible)]
        self.epoch=0
        self.vis=Visible(0,0,0,0,1)

    def top(self,raw):
        token,score=ct.c_uint32(),ct.c_uint32()
        if self.lib.c29_top1(raw,ct.byref(token),ct.byref(score))!=0:
            raise ValueError("invalid four-window result")
        return token.value,score.value

    def tx(self,steps,stores=3):
        self.epoch+=1
        x=Tx()
        assert self.lib.c29_begin(ct.byref(x),ct.byref(self.vis),self.epoch,steps,stores)==0
        return x

    def publish(self,tx,accepted,draft,*,expect=0):
        out=Visible()
        n=self.lib.c29_publish(ct.byref(tx),accepted,draft,ct.byref(out))
        if n!=expect:
            raise ValueError(f"C relay commit expected {expect}, got {n}")
        if not n:
            self.vis=out

    def complete(self,tx,accepted,draft):
        for ticket in (3,1):
            assert self.lib.c29_retire(ct.byref(tx),tx.epoch,ticket,1)==0
        assert self.lib.c29_irq(ct.byref(tx),tx.epoch,1)==0
        old=self.vis.values()
        self.publish(tx,accepted,draft,expect=-1)
        assert self.vis.values()==old
        assert self.lib.c29_retire(ct.byref(tx),tx.epoch,2,1)==0
        self.publish(tx,accepted,draft)


def retain_same(online,gold):
    ending=state_bytes(online)
    if ending!=state_bytes(gold):
        raise AssertionError("DN, conv or KV committed state differs from independent loop")
    return ending


def trial(model,plan,relay,state,draft,last_hidden,x0,x1,forced):
    before=relay.vis.values()
    base=state.snapshot()
    draftbase=draft.snapshot()
    _,ll,_=layer_plan(model,plan,x0,state)
    expected=relay.top(candidates(ll))[0]
    if forced:
        x1=(expected+1)%248320
    accepted=x1==expected
    _,result,_=layer_plan(model,plan,x1,state)
    trial_state=state_bytes(state)
    state.restore(base)
    draft.restore(draftbase)
    tx=relay.tx(2)
    if accepted:
        relay.complete(tx,2,2)
        for token in (x0,x1):
            model.draft(token,last_hidden,draft,False)
            last_hidden,_=model.step(token,state)
        assert trial_state==state_bytes(state)
    else:
        for j in (1,2,3):
            assert relay.lib.c29_retire(ct.byref(tx),tx.epoch,j,1)==0
        assert relay.lib.c29_irq(ct.byref(tx),tx.epoch,1)==0
        relay.publish(tx,1,1,expect=-2)
        assert relay.vis.values()==before
        replay=relay.tx(1)
        assert relay.lib.c29_retire(ct.byref(replay),tx.epoch,1,1)!=0
        relay.complete(replay,1,1)
        model.draft(x0,last_hidden,draft,False)
        _,r=model.step(x0,state)
        checked(ll,r)
    assert relay.vis.kv_tail==state.pos and relay.vis.draft_tail==draft.pos
    ending=state_bytes(state)
    state.restore(base)
    draft.restore(draftbase)
    return dict(actual_mtp=not forced,proposal=x1,target=expected,accepted=accepted,
                published=relay.vis.values(),trial_logits_sha256=digest(result),state=ending)


def failing_write(r):
    before=r.vis.values()
    tx=r.tx(1)
    for ticket in (1,2,3):
        assert r.lib.c29_retire(ct.byref(tx),tx.epoch,ticket,int(ticket!=2))==0
    assert r.lib.c29_irq(ct.byref(tx),tx.epoch-1,1)!=0
    assert r.lib.c29_irq(ct.byref(tx),tx.epoch,1)==0
    r.publish(tx,1,1,expect=-1)
    return r.vis.values()==before


def live(model,plan,lib,output,steps):
    relay=Relay(lib)
    oracle=State(); state=State(); draft=State(); draft.pos=1
    emitted=[]; trace=[]; proposals=[]
    previous=None
    next_seed=[248045,872]
    t0=time.perf_counter()
    for ix in range(2+steps):
        token=next_seed[ix] if ix<2 else chosen
        if ix>=2:
            emitted.append(token)
        if previous is not None:
            model.draft(token,previous,draft,False)
        begin=time.perf_counter_ns()
        hidden,logits,_=layer_plan(model,plan,token,state)
        hidden0,logits0=model.step(token,oracle)
        checked(hidden,hidden0); checked(logits,logits0)
        ending=retain_same(state,oracle)
        raw=candidates(logits)
        merge0=time.perf_counter_ns()
        chosen,bits=relay.top(raw)
        merge_ns=time.perf_counter_ns()-merge0
        assert chosen==int(np.argmax(logits0))
        relay.complete(relay.tx(1),1,int(ix>0))
        assert relay.vis.kv_tail==state.pos and relay.vis.draft_tail==draft.pos
        if ix>=1:
            draftbase=draft.snapshot()
            _,proposal=model.draft(chosen,hidden,draft)
            proposals.append(dict(pos=state.pos,base=state.snapshot(),draft=draftbase,hidden=hidden.copy(),
                                  current=chosen,proposal=relay.top(candidates(proposal))[0],visible=relay.vis.values()))
            draft.restore(draftbase)
        trace.append(dict(input=token,next=chosen,score_bits=f"{bits:08x}",merge_ns=merge_ns,
                          cpu_loop_ns=time.perf_counter_ns()-begin,hidden_sha256=digest(hidden),
                          logits_sha256=digest(logits),visible=relay.vis.values(),state=ending))
        output.joinpath(f"top1-{ix:02d}.bin").write_bytes(raw)
        if ix==1:
            np.save(output/"prefill-logits.npy",logits,allow_pickle=False)
        previous=hidden

    # Restore snapshots newest-first so every earlier prefix still exists.
    mtp=[]
    for at in reversed(proposals):
        state.restore(at["base"]); draft.restore(at["draft"])
        r=Relay(lib)
        r.vis=Visible(**at["visible"]); r.epoch=r.vis.epoch
        event=trial(model,plan,r,state,draft,at["hidden"],at["current"],at["proposal"],False)
        mtp.append(event)
    at=proposals[0]
    r=Relay(lib); r.vis=Visible(**at["visible"]); r.epoch=r.vis.epoch
    mtp.append(trial(model,plan,r,state,draft,at["hidden"],at["current"],at["proposal"],True))
    assert failing_write(r)
    result=dict(seed=next_seed,greedy=emitted,cpu_byte_exact=True,backend="live C26/C29 CPU tile emulation",
                physical_p2b=False,seconds=time.perf_counter()-t0,steps=trace,mtp=mtp,
                natural_accepts=sum(row["accepted"] for row in mtp if row["actual_mtp"]),
                natural_rejects=sum(not row["accepted"] for row in mtp if row["actual_mtp"]),
                stale_epoch_ignored=True,failed_B_did_not_publish=True)
    (output/"trace.json").write_text(json.dumps(result,indent=2)+"\n")
    print(f"C29_PS_RELAY_PASS {output.name} live={len(emitted)} accepts={result['natural_accepts']} "
          f"rejects={result['natural_rejects']} tokens={emitted}",flush=True)


def accuracy(source,root):
    fp=Model(Weight(source)); state=State()
    for token in (248045,872):
        _,gold=fp.step(token,state)
    scores={}
    for label in ("W4zp","INT8G128"):
        q=np.load(root/label/"prefill-logits.npy",allow_pickle=False).astype(np.float64)
        f=gold.astype(np.float64)
        u=q-q.max(); v=f-f.max()
        qp=np.exp(u); fpref=np.exp(v)
        kl=(fpref/fpref.sum())@(v-math.log(float(fpref.sum()))-u+math.log(float(qp.sum())))
        scores[label]=dict(cosine=float(q@f/(np.linalg.norm(q)*np.linalg.norm(f))),kl=float(kl),
                           top1=int(np.argmax(q)),fp32_top1=int(np.argmax(f)),max_abs=float(np.max(abs(q-f))))
    root.joinpath("first-logits-vs-fp32.json").write_text(json.dumps(scores,indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("source","plan","w4","i8","math_lib","ps_lib","out"):
        p.add_argument(arg,type=Path)
    p.add_argument("--steps",type=int,default=8)
    a=p.parse_args()
    if a.steps<8:
        p.error("C29 qualification requires at least eight generated tokens")
    plan=json.loads(a.plan.read_bytes())
    a.out.mkdir(parents=True,exist_ok=True)
    for name,cls,pack in (("W4zp",Weight,a.w4),("INT8G128",Int8Weight,a.i8)):
        out=a.out/name
        out.mkdir(exist_ok=True)
        live(Model(cls(a.source,pack,a.math_lib)),plan,a.ps_lib,out,a.steps)
    accuracy(a.source,a.out)


if __name__=="__main__":
    main()
