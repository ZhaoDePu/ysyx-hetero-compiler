"""Text-only Qwen3.5 FP32 and Gen2 static-pack reference, one token at a time."""
import ctypes as ct
import json
from pathlib import Path
import mmap
import numpy as np

from tools.c11_qwen_export import fp32
from tools.c26.checkpoint import assets

PREFIX="model.language_model."


def sigmoid(x):
    return np.float32(1)/(1+np.exp(-np.clip(x,-80,80)))


def silu(x):
    return x*sigmoid(x)


def rms(x,w):
    return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+np.float32(1e-6))*w


def unit(x):
    return x/np.sqrt(np.sum(x*x,axis=-1,keepdims=True)+np.float32(1e-6))


def kv8(x):
    scale=np.maximum(1,np.floor(np.max(np.abs(x),axis=-1,keepdims=True)*65536/127+.5))/65536
    return (np.clip(np.copysign(np.floor(np.abs(x/scale)+.5),x),-127,127)*scale).astype(np.float32)


def recurrent(s,q,k,v,alpha,beta):
    s=s*alpha[:,None,None]
    memory=np.einsum("hij,hi->hj",s,k)
    delta=(v-memory)*beta[:,None]
    s+=k[:,:,None]*delta[:,None,:]
    return s,np.einsum("hij,hi->hj",s,q)


class Weight:
    def __init__(self, root, pack=None, library=None):
        self.config,self.index,self.images=assets(root)
        self.small={}
        self.pack=pack
        if pack is not None:
            self.meta=json.loads(pack.with_suffix(".json").read_text())
            with pack.open("rb") as stream:
                self.mem=mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_COPY)
            self.base=ct.addressof(ct.c_char.from_buffer(self.mem))
            self.lib=ct.CDLL(str(library))
            args=[ct.c_void_p]*3+[ct.c_uint]*4
            self.lib.c26_project.argtypes=args+[ct.c_void_p]*2
            self.lib.c26_project.restype=None
            self.lib.c26_embed.argtypes=args+[ct.c_uint,ct.c_void_p]
            self.lib.c26_embed.restype=None

    def tensor(self,key):
        source=self.images[self.index[key]]
        rec=source.directory[key]
        dtype={"F32":"<f4","BF16":"<u2"}[rec["dtype"]]
        return np.ndarray(rec["shape"],dtype,source.image,source.base+rec["data_offsets"][0])

    def as_float(self,x):
        return fp32(x) if x.dtype.kind=="u" else x

    def auxiliary(self,key):
        if key not in self.small:
            if self.pack:
                m=self.meta["extras"][key]
                self.small[key]=np.ndarray(m["shape"],"<f4",self.mem,m["offset"])
            else:
                self.small[key]=self.as_float(self.tensor(key))
        return self.small[key]

    def matrix(self,key):
        m=self.meta["matrices"][key]
        return (self.base+m["packed"],self.base+m["scale"],self.base+m["zero"] if m["zero"] else None,
                m["rows"],m["columns"],self.meta["format"],m["group"])

    def project(self,key,x):
        if self.pack:
            a=np.ascontiguousarray(x,dtype=np.float32)
            m=self.matrix(key)
            out=np.empty(m[3],np.float32)
            self.lib.c26_project(*m,a.ctypes.data,out.ctypes.data)
            return out
        t=self.tensor(key)
        out=np.empty(t.shape[0],np.float32)
        for lo in range(0,len(out),2048):
            hi=min(lo+2048,len(out))
            out[lo:hi]=self.as_float(t[lo:hi])@x
        return out

    def embed(self,tok):
        key=PREFIX+"embed_tokens.weight"
        if self.pack:
            m=self.matrix(key)
            y=np.empty(m[4],np.float32)
            self.lib.c26_embed(*m,tok,y.ctypes.data)
            return y
        return self.as_float(self.tensor(key)[tok])


class State:
    def __init__(self):
        self.pos=0
        self.linear={}
        self.kv={}

    def snapshot(self):
        # Stored recurrent and conv arrays are copy-on-write in the Python model.
        return self.pos,self.linear.copy(),{k:len(v) for k,v in self.kv.items()}

    def restore(self, snap):
        self.pos,self.linear,counts=snap
        self.linear=self.linear.copy()
        for key in list(self.kv):
            if key in counts:
                del self.kv[key][counts[key]:]
            else:
                del self.kv[key]


class Model:
    def __init__(self,w):
        self.w=w
        self.c=w.config
        c=self.c
        self.lh=c["linear_num_value_heads"]
        self.lkd=c["linear_key_head_dim"]
        self.lvd=c["linear_value_head_dim"]
        if self.lh!=c["linear_num_key_heads"] or self.lkd!=self.lvd or c["linear_conv_kernel_dim"]!=4:
            raise ValueError("unsupported grouped DeltaNet geometry")
        self.conv_dim=self.lh*self.lkd*3
        self.h=c["num_attention_heads"]
        self.kvh=c["num_key_value_heads"]
        self.d=c["head_dim"]
        self.rdim=int(self.d*c["rope_parameters"]["partial_rotary_factor"])
        self.inv=np.power(c["rope_parameters"]["rope_theta"],-np.arange(0,self.rdim,2,dtype=np.float32)/self.rdim)

    def lin(self,key,x):
        return self.w.project(key+".weight",x)

    def norm(self,s,x):
        return rms(x,self.w.auxiliary(s+".weight")+1)

    def rope(self,x,pos):
        a,b=np.split(x[:,:self.rdim],2,axis=-1)
        c=np.cos(self.inv*pos)
        s=np.sin(self.inv*pos)
        return np.concatenate((a*c-b*s,a*s+b*c,x[:,self.rdim:]),axis=-1).astype(np.float32)

    def linear(self,s,x,state,capture=None):
        a0=self.lin(s+"in_proj_a",x)
        decay_bias=self.w.auxiliary(s+"dt_bias")
        neg_a=-np.exp(self.w.auxiliary(s+"A_log"))
        a=a0+decay_bias
        b0=self.lin(s+"in_proj_b",x)
        alpha=np.exp(neg_a*np.logaddexp(np.float32(0),a))
        beta=sigmoid(b0)
        proj=self.lin(s+"in_proj_qkv",x)
        if s in state.linear:
            history,ssm=state.linear[s]
        else:
            history=np.zeros((self.conv_dim,3),np.float32)
            ssm=np.zeros((self.lh,self.lkd,self.lvd),np.float32)
        window=np.concatenate((history,proj[:,None]),axis=-1)
        y=silu(np.sum(window*self.w.auxiliary(s+"conv1d.weight")[:,0,:],axis=-1))
        q,k,v=np.split(y,[self.conv_dim//3,self.conv_dim*2//3])
        q=unit(q.reshape(self.lh,self.lkd))/np.float32(np.sqrt(self.lkd))
        k=unit(k.reshape(self.lh,self.lkd))
        v=v.reshape(self.lh,self.lvd)
        ss2,out=recurrent(ssm,q,k,v,alpha,beta)
        state.linear[s]=window[:,1:].copy(),ss2
        z=self.lin(s+"in_proj_z",x).reshape(self.lh,self.lvd)
        if capture is not None:
            capture.update(alpha=alpha,beta=beta,query=q,key=k,value=v,state_before=ssm,state_after=ss2,
                           dn=out,normalized=x,a0=a0,b0=b0,decay_bias=decay_bias,neg_a=neg_a,conv=window,
                           conv_weight=self.w.auxiliary(s+"conv1d.weight")[:,0,:])
        return self.lin(s+"out_proj",(rms(out,self.w.auxiliary(s+"norm.weight"))*silu(z)).ravel())

    def attention(self,s,x,state,capture=None):
        q,g=np.split(self.lin(s+"q_proj",x).reshape(self.h,2*self.d),2,axis=-1)
        q=self.rope(self.norm(s+"q_norm",q),state.pos)
        k=self.rope(self.norm(s+"k_norm",self.lin(s+"k_proj",x).reshape(self.kvh,self.d)),state.pos)
        v=self.lin(s+"v_proj",x).reshape(self.kvh,self.d)
        if self.w.pack:
            k,v=kv8(k),kv8(v)
        window=state.kv.setdefault(s,[])
        window.append((k,v))
        keys,values=(np.asarray(t).transpose(1,0,2) for t in zip(*window))
        qp=q.reshape(self.kvh,self.h//self.kvh,self.d)
        score=(qp@keys.transpose(0,2,1))/np.float32(np.sqrt(self.d))
        prob=np.exp(score-score.max(axis=-1,keepdims=True))
        prob/=prob.sum(axis=-1,keepdims=True)
        mix=(prob@values).reshape(self.h,self.d)
        if capture is not None:
            capture.update(query=q,key=k,value=v,gate=g,normalized=x,pv=mix)
        return self.lin(s+"o_proj",(mix*sigmoid(g)).ravel())

    def layer(self,s,x,state,kind,capture=None):
        n=self.norm(s+"input_layernorm",x)
        if kind=="linear_attention":
            x=x+self.linear(s+"linear_attn.",n,state,capture)
        elif kind=="full_attention":
            x=x+self.attention(s+"self_attn.",n,state,capture)
        else:
            raise ValueError(kind)
        n=self.norm(s+"post_attention_layernorm",x)
        return x+self.lin(s+"mlp.down_proj",silu(self.lin(s+"mlp.gate_proj",n))*self.lin(s+"mlp.up_proj",n))

    def step(self,token,state,output=True,capture=None):
        x=self.w.embed(token)
        for i,kind in enumerate(self.c["layer_types"]):
            layer_capture=capture.setdefault(str(i),{}) if capture is not None and i in (0,3) else None
            x=self.layer(f"{PREFIX}layers.{i}.",x,state,kind,layer_capture)
        state.pos+=1
        y=self.norm(PREFIX+"norm",x)
        return y,self.lin(PREFIX+"embed_tokens",y) if output else None

    def draft(self,token,hidden,cache,output=True):
        inp=self.norm("mtp.pre_fc_norm_embedding",self.w.embed(token))
        hin=self.norm("mtp.pre_fc_norm_hidden",hidden)
        x=self.lin("mtp.fc",np.concatenate((inp,hin)))
        x=self.layer("mtp.layers.0.",x,cache,"full_attention")
        cache.pos+=1
        y=self.norm("mtp.norm",x)
        return y,self.lin(PREFIX+"embed_tokens",y) if output else None
