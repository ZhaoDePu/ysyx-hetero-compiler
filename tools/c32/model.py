
"""Candidate Wave2 arithmetic model. Trace audit addresses TC raw s32 words."""
import ctypes as ct
from pathlib import Path

import numpy as np

from tools.c26.reference import Model as OldModel
from tools.c30.cpu import Dense

FAST_MIN=-(1<<22)
FAST_MAX=(1<<22)-1
ONE=0x3f800000
P=ct.c_void_p
U=ct.c_uint


def f32(x):
    return np.ascontiguousarray(x,dtype="<f4")


def ptr(x):
    return x.ctypes.data if x is not None else None


def fword(x):
    return int(np.float32(x).view("<u4"))


class AuditedDense(Dense):
    def __init__(self,*args):
        super().__init__(*args)
        self.lib.c32_native_w4_raw.argtypes=[P,U,U,U,P,P]
        self.lib.c32_native_w4_raw.restype=None
        self.audit={}

    def project(self,key,x):
        addr,n,k,g,mx=self.native_matrix(key)
        x=f32(x)
        if mx or g!=64 or x.shape!=(k,) or not np.isfinite(x).all():
            raise ValueError("single-plane W4/G64 projection contract")
        raw=np.empty(n,dtype="<i4")
        self.lib.c32_native_w4_raw(addr,n,k,g,ptr(x),ptr(raw))
        lo,hi=int(raw.min()),int(raw.max())
        record=self.audit.setdefault(key,dict(min=lo,max=hi,rows=n,invocations=0,
                                              fast=0,wide=0,outside_values=0))
        record["min"]=min(lo,record["min"])
        record["max"]=max(hi,record["max"])
        record["invocations"]+=1
        if lo>=FAST_MIN and hi<=FAST_MAX:
            record["fast"]+=1
            biased=(raw+0x4b400000).view("<f4")
            return (biased-np.float32(12582912.0))*np.float32(2**-16)
        record["wide"]+=1
        record["outside_values"]+=int(np.count_nonzero((raw<FAST_MIN)|(raw>FAST_MAX)))
        return raw.astype(np.float32)*np.float32(2**-16)


class Wave2(OldModel):
    def __init__(self,w,library):
        super().__init__(w)
        self.fx=ct.CDLL(str(Path(library)))
        for name,types in (
            ("c32_norm",[P,P,U,U,U,U,P]),
            ("c32_conv",[P,P,U,P]),
            ("c32_gate",[P,P,U,U,P]),
            ("c32_dn_heads",[P,P,P,P,P,P,U,P,P]),
            ("c32_attention",[P,P,P,U,U,U,U,P]),
            ("c26_rope",[P,P,P,P,P]),
            ("c26_vc_extension",[U,P,P]),
        ):
            fn=getattr(self.fx,name)
            fn.argtypes=types
            fn.restype=None
        if (self.lkd,self.lvd,self.d)!=(128,128,256):
            raise ValueError("unsupported Wave2 reduction shape")
        self.neg_a={}

    def normalize(self,x,w=None,unit=False,extra=ONE):
        x=f32(x)
        o=np.empty_like(x)
        n=x.shape[-1]
        if n%16 or (w is not None and w.shape!=(n,)):
            raise ValueError("invalid normalization geometry")
        self.fx.c32_norm(ptr(x),ptr(w),x.size//n,n,unit,extra,ptr(o))
        return o

    def norm(self,s,x):
        return self.normalize(x,f32(self.w.auxiliary(s+".weight")+1))

    def rope(self,x,pos):
        a,b=(f32(t) for t in np.split(x[:,:self.rdim],2,axis=-1))
        theta=(self.inv*pos).astype(np.float64)
        theta=np.where(np.abs(theta)>np.pi,(theta+np.pi)%(2*np.pi)-np.pi,theta)
        theta=f32(np.broadcast_to(theta,a.shape))
        out_a,out_b=np.empty_like(a),np.empty_like(b)
        for i in range(0,a.size,16):
            self.fx.c26_rope(*(ptr(t.ravel()[i:]) for t in (a,b,theta,out_a,out_b)))
        return np.concatenate((out_a,out_b,x[:,self.rdim:]),axis=-1)

    def gated(self,x,w,fn=5):
        a,b=(f32(z) for z in (x,w))
        if a.shape!=b.shape:
            raise ValueError("gate shape mismatch")
        result=np.empty_like(a)
        self.fx.c32_gate(ptr(a),ptr(b),a.size,fn,ptr(result))
        return result

    def linear(self,s,x,state,capture=None):
        a0,b0=(self.lin(s+"in_proj_"+letter,x) for letter in ("a","b"))
        bias=self.w.auxiliary(s+"dt_bias")
        if s not in self.neg_a:
            self.neg_a[s]=f32(-np.exp(self.w.auxiliary(s+"A_log")))
        gates=f32(np.stack((a0,bias,self.neg_a[s],b0)))
        tmp=np.zeros((9,16),dtype="<f4")
        self.fx.c26_vc_extension(0,ptr(gates),ptr(tmp))
        alpha,beta=tmp[4],tmp[5]
        proj=self.lin(s+"in_proj_qkv",x)
        old=state.linear.get(s)
        if old is not None:
            hist,prior=old
        else:
            hist=np.zeros((self.conv_dim,3),np.float32)
            prior=np.zeros((self.lh,self.lvd,self.lkd),np.float32)
        window=f32(np.concatenate((hist,proj[:,None]),axis=-1))
        conv=f32(self.w.auxiliary(s+"conv1d.weight")[:,0,:])
        out=np.empty(self.conv_dim,np.float32)
        self.fx.c32_conv(ptr(window),ptr(conv),len(out),ptr(out))
        q,k,v=(f32(t.reshape(self.lh,self.lkd)) for t in np.split(out,3))
        q=self.normalize(q,unit=True,extra=fword(1/np.sqrt(self.lkd)))
        k=self.normalize(k,unit=True)
        nex=np.empty_like(prior)
        result=np.empty_like(v)
        self.fx.c32_dn_heads(*(ptr(z) for z in (prior,q,k,v,alpha,beta)),self.lh,ptr(nex),ptr(result))
        state.linear[s]=window[:,1:].copy(),nex
        z=self.lin(s+"in_proj_z",x).reshape(self.lh,self.lvd)
        if capture is not None:
            capture.update(normalized=x,query=q,key=k,value=v,alpha=alpha.copy(),beta=beta.copy(),
                           state_before=prior,state_after=nex,conv=window,conv_weight=conv,dn=result)
        return self.lin(s+"out_proj",self.gated(z,self.normalize(result,self.w.auxiliary(s+"norm.weight"))).ravel())

    def attention(self,s,x,state,capture=None):
        from tools.c26.reference import kv8
        q,g=np.split(self.lin(s+"q_proj",x).reshape(self.h,2*self.d),2,axis=-1)
        q=self.rope(self.norm(s+"q_norm",q),state.pos)
        k=self.rope(self.norm(s+"k_norm",self.lin(s+"k_proj",x).reshape(self.kvh,self.d)),state.pos)
        v=self.lin(s+"v_proj",x).reshape(self.kvh,self.d)
        k,v=kv8(k),kv8(v)
        window=state.kv.setdefault(s,[])
        window.append((k,v))
        keys,values=(f32(z) for z in zip(*window))
        mix=np.empty_like(q)
        self.fx.c32_attention(ptr(q),ptr(keys),ptr(values),self.d,self.h,self.kvh,len(window),ptr(mix))
        if capture is not None:
            capture.update(normalized=x,query=q,key=k,value=v,gate=g,pv=mix)
        return self.lin(s+"o_proj",self.gated(g,mix,3).ravel())

    def layer(self,s,x,state,kind,capture=None):
        n=self.norm(s+"input_layernorm",x)
        op=self.linear if kind=="linear_attention" else self.attention
        x=x+op(s+("linear_attn." if kind=="linear_attention" else "self_attn."),n,state,capture)
        n=self.norm(s+"post_attention_layernorm",x)
        gate=self.lin(s+"mlp.gate_proj",n)
        up=self.lin(s+"mlp.up_proj",n)
        product=self.gated(gate,up)
        if capture is not None:
            capture.update(swiglu_gate=gate,swiglu_up=up,swiglu_product=product)
        return x+self.lin(s+"mlp.down_proj",product)
