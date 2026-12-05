"""Compare the actual compact DDR streams with C41 per projection and layer."""
import argparse
import ctypes as ct
import json
import mmap
from pathlib import Path

import numpy as np

from tools.c26.reference import PREFIX, State
from tools.c28.decode_gold import digest,state_bytes
from tools.c32.model import AuditedDense, f32, ptr
from tools.c34.capture import LayerCapture
from tools.c34.kv import encode
from tools.c42.wimage import HEAD


class WImage(AuditedDense):
    def __init__(self,source,old,native,image,golden):
        super().__init__(source,old,native)
        self.directory=json.loads((image/"wimage.json").read_bytes())
        self.buffers=[]
        self.bases=[]
        for name in ("w4.bin","scale-zp.bin","aux.bin"):
            with (image/name).open("rb") as f:
                buf=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_COPY)
            self.buffers.append(buf)
            self.bases.append(ct.addressof(ct.c_char.from_buffer(buf)))
        self.gen=ct.CDLL(str(golden))
        self.gen.gen3_tc_w4.argtypes=[ct.c_void_p]*2+[ct.c_uint]*3+[ct.c_void_p]*3
        self.gen.gen3_tc_w4.restype=ct.c_int
        self.stats={}
        for name in self.meta["extras"]:
            old_aux=super().auxiliary(name)
            meta=self.directory["aux"][name]
            new_aux=np.ndarray(meta["shape"],"<f4",self.buffers[2],meta["offset"])
            if old_aux.tobytes()!=new_aux.tobytes():
                raise ValueError(f"auxiliary bytes differ for {name}")
            self.small[name]=new_aux

    def tc(self,name,x):
        c=self.directory["matrices"][name]
        n,k=c["n"],c["k"]
        x=f32(x).reshape(-1,k)
        raw=np.empty((len(x),n),"<i4")
        audit=(ct.c_uint64*3)()
        if self.gen.gen3_tc_w4(self.bases[0]+c["weight_offset"],self.bases[1]+c["meta_offset"],
                              n,k,len(x),ptr(x),ptr(raw),audit):
            raise ValueError(f"invalid compact image: {name}")
        native=self.native_matrix(name)
        legacy=np.empty(n,"<i4")
        for i in range(len(x)):
            self.lib.c32_native_w4_raw(*native[:4],ptr(x[i]),ptr(legacy))
            if legacy.tobytes()!=raw[i].tobytes():
                j=int(np.flatnonzero(legacy!=raw[i])[0])
                raise ValueError(f"{name}, row {i}, col {j}: compact {raw[i,j]} vs C41 {legacy[j]}")
        s=self.stats.setdefault(name,dict(outputs=0,saturated_groups=0,max_prefix_abs=0,max_sum_of_abs_terms=0))
        s["outputs"]+=raw.size
        s["saturated_groups"]+=audit[1]
        s["max_prefix_abs"]=max(s["max_prefix_abs"],audit[0])
        s["max_sum_of_abs_terms"]=max(s["max_sum_of_abs_terms"],audit[2])
        return raw

    def project(self,name,x):
        return self.tc(name,x)[0].astype(np.float32)*np.float32(2**-16)


def hexwords(path,value):
    raw=np.ascontiguousarray(value).view("<u4").ravel()
    path.write_text("".join(f"{int(w):08x}\n" for w in raw))


def run(a):
    weights=WImage(a.source,a.weights,a.native,a.image,a.golden)
    model=LayerCapture(weights,a.wave,capture_layers=range(24))
    ref=json.loads(a.history.read_bytes())["steps"][:a.positions]
    a.out.mkdir()
    st=State()
    results=[]
    l0_inputs=[]
    gen=weights.gen
    gen.gen3_dne_row.argtypes=[ct.c_void_p]*6+[ct.c_uint]*2+[ct.c_int]*2+[ct.c_void_p]*2
    gen.gen3_dne_row.restype=ct.c_int
    for gold in ref:
        pos=gold["position"]
        token=gold["input"]
        trace={}
        model.step(token,st,capture=trace)
        hidden=model.norm(PREFIX+"norm",trace[23]["layer_out"])
        logits=model.lin(HEAD.removesuffix(".weight"),hidden)
        # C41 compiler acceptance uses these same decoder prompts.
        if (digest(hidden)!=gold["hidden_sha256"] or digest(logits)!=gold["logits_sha256"]
                or state_bytes(st)!=gold["state"]
                or [digest(trace[i]["layer_out"]) for i in range(24)]!=gold["layers"]):
            raise ValueError(f"ordered C41 trace hash mismatch at position {pos}")
        if int(logits.argmax())!=gold["token"]:
            raise ValueError("tied vocabulary top-1 differs")
        l0_inputs.append(trace[0]["normalized"].copy())
        layer0=trace[0]
        dn_next=np.empty_like(layer0["state_after"])
        dn_out=np.empty_like(layer0["dn"])
        for head in range(dn_next.shape[0]):
            for row in range(dn_next.shape[1]):
                old=layer0["state_before"][head,row]
                k=layer0["key"][head]
                q=layer0["query"][head]
                v=layer0["value"][head,row:row+1]
                alpha,beta=(layer0[key][head:head+1] for key in ("alpha","beta"))
                if gen.gen3_dne_row(*(ptr(x) for x in (old,k,q,v,alpha,beta)),1,1,0,1,
                                   ptr(dn_next[head,row]),ptr(dn_out[head,row:])):
                    raise ValueError("failed true DNE component replay")
        if (dn_next.tobytes()!=layer0["state_after"].tobytes()
            or dn_out.tobytes()!=layer0["dn"].tobytes()):
            raise ValueError("true DNE component mismatch")
        for layer in (0,3):
            record=trace[layer].copy()
            if layer==3:
                key=f"weight:{PREFIX}layers.3.self_attn.v_proj"
                pack,_=encode(np.concatenate((record["rope_k"],record[key].reshape(2,256))))
                record["native_kv_record"]=np.frombuffer(pack,"u1")
            np.savez_compressed(a.out/f"L{layer:02d}-pos{pos}.npz",**record)
            for field in ("layer_input","layer_out"):
                hexwords(a.out/f"L{layer:02d}-pos{pos}-{field}.hex",record[field])
        windows=[]
        head_blocks={}
        entry=weights.directory["matrices"][HEAD]
        stride=entry["k"]//64
        hexwords(a.out/f"head-pos{pos}-activation.hex",hidden)
        for start in range(0,len(logits),65536):
            end=min(start+65536,len(logits))
            best=start+int(logits[start:end].argmax())
            sample=np.r_[np.arange(start,start+16),np.arange(best&~15,(best&~15)+16)]
            for first in (start,best&~15):
                w_at=entry["weight_offset"]+first//16*stride*512
                m_at=entry["meta_offset"]+first//16*stride*40
                for label,stream,offset,size in (("weight",0,w_at,stride*512),
                                                  ("meta",1,m_at,stride*40)):
                    head_blocks[f"{label}_{first}"]=np.frombuffer(
                        weights.buffers[stream][offset:offset+size],"u1")
                head_blocks[f"logits_{first}"]=logits[first:first+16].copy()
            windows.append(dict(start=start,end=end,winner=best,sample_ids=sample.tolist(),
                sample_fp32_bits=[f"{int(x):08x}" for x in logits[sample].view("<u4")]))
        np.savez_compressed(a.out/f"head-pos{pos}-windows.npz",activation=hidden,**head_blocks)
        result=dict(position=pos,input=token,token=gold["token"],layers=24,
                    raw_projection_bytediff=0,logits_sha256=digest(logits),
                    full_logits_bytes=logits.nbytes,windows=windows,state_exact=True,
                    dne_rows_verified=dn_next.shape[0]*dn_next.shape[1])
        results.append(result)
        (a.out/"replay.json").write_text(json.dumps({"steps":results,"projection_audit":weights.stats},
                                                   indent=2)+"\n")
        print(pos,result["token"],result["full_logits_bytes"],flush=True)
    inputs=np.stack([l0_inputs[i%len(l0_inputs)] for i in range(4)])
    for m in (1,2,4):
        weights.tc(PREFIX+"layers.0.linear_attn.in_proj_qkv.weight",inputs[:m])
    (a.out/"replay.json").write_text(json.dumps({"steps":results,"projection_audit":weights.stats,
                                               "true_projection_m_slots":[1,2,4]},indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","weights","native","wave","image","golden","history","out"):
        p.add_argument(key,type=Path)
    p.add_argument("--positions",type=int,choices=range(1,9),default=2)
    run(p.parse_args())
