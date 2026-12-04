
"""Probe frozen VC numerics at actual Qwen3.5-0.8B Layer 0 and 3 boundaries."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from tools.c26.reference import Model, PREFIX, rms, silu
from tools.c30.cpu import Dense
from tools.vc_asm import assemble


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def macro(source,name,loop=False):
    lines=source.read_text().splitlines()
    first=lines.index("@"+name)
    end=lines.index("END",first)
    body=lines[first+1:end]
    if loop:
        body=["LOOP work",*body,"AGAIN"]
    return "\n".join(["@"+name,*body,"END"])+"\n"


def fp32(x):
    return np.ascontiguousarray(x,dtype="<f4")


def scalar(x):
    s=np.zeros(16,"<f4")
    s[0]=x
    return s


def fixture(out,name,source,inputs,cpu,gold,input_sha):
    sub=out/name
    sub.mkdir(parents=True,exist_ok=False)
    binary,entries=assemble(source)
    assert len(entries)==1
    (sub/"vc.bin").write_bytes(binary)
    (sub/"code.hex").write_text("".join(f"{word:08x}\n" for (word,) in struct.iter_unpack("<I",binary)))
    with (sub/"input.hex").open("w") as f:
        for slot,data in inputs.items():
            data=fp32(data).reshape(-1,16)
            if len(data)>255:
                raise ValueError("VC fixture exceeds one job")
            f.write(f"@{slot*256:03x}\n")
            for row in data:
                f.write(row.tobytes()[::-1].hex()+"\n")
    fields={str(k):len(v)//16 for k,v in cpu.items()}
    record=dict(name=name,rows=max(np.size(v)//16 for v in inputs.values()),slots=fields,
                stores=sum(fields.values()),words=len(binary)//4,source_activation_sha256=input_sha)
    (sub/"case.json").write_text(json.dumps(record,indent=2)+"\n")
    for k,v in cpu.items():
        reference=fp32(v).ravel()
        reference.tofile(sub/f"cpu-slot{k}.bin")
        actual=fp32(gold[k]).ravel()
        if actual.shape!=reference.shape:
            raise ValueError("golden and CPU shapes disagree")
        actual.tofile(sub/f"vc-oracle-slot{k}.bin")


def prepare(c30,c26,c28,projection_lib,oracle_lib,out):
    model=Model(Dense(c26/"source"/"0.8B",c30/"models"/"0.8B-f1-gen21.bin",projection_lib))
    raw=c28/"decode"/"gold"/"0.8B"/"f1"
    x0,x3=(np.load(raw/f"L{layer}.npz") for layer in (0,3))
    h0,h3=(sha(raw/f"L{layer}.npz") for layer in (0,3))
    lib=ct.CDLL(str(oracle_lib))
    p=ct.c_void_p
    for name,args in (("c31_rms",[p,p,ct.c_uint,ct.c_uint32,ct.c_uint32,p]),
                      ("c26_vc_extension",[ct.c_uint,p,p]),("c26_rope",[p]*5)):
        f=getattr(lib,name)
        f.argtypes=args
        f.restype=None
    address=lambda a:a.ctypes.data
    for layer,x,h in ((0,x0,h0),(3,x3,h3)):
        inp=fp32(x["residual_in"])
        weights=fp32(model.w.auxiliary(f"{PREFIX}layers.{layer}.input_layernorm.weight")+1)
        if rms(inp,weights).tobytes()!=x["normalized"].tobytes():
            raise ValueError("archived RMSNorm source no longer matches C26")
        eps,inv=scalar(1e-6),scalar(1/len(inp))
        o=np.zeros_like(inp)
        lib.c31_rms(address(inp),address(weights),len(inp),
                    inv.view("<u4")[0],eps.view("<u4")[0],address(o))
        fixture(out,f"l{layer}-rms",(HERE/"rms.vcs").read_text(),
                {0:inp,1:weights,3:eps,4:inv},{2:x["normalized"]},{2:o},h)

    ext=ROOT/"tools/c26/q35_vc.vcs"
    a=fp32(np.stack([x0[k] for k in ("a0","decay_bias","neg_a","b0")]))
    y=np.zeros((9,16),dtype="<f4")
    lib.c26_vc_extension(0,address(a),address(y))
    fixture(out,"l0-alpha-beta",macro(ext,"q35_alpha_beta"),dict(enumerate(a)),
            {4:x0["alpha"],5:x0["beta"]},{4:y[4],5:y[5]},h0)
    for part in range(2):
        c,w=(x0[k][part*3072:(part+1)*3072] for k in ("conv","conv_weight"))
        c,w=fp32(c.T),fp32(w.T)
        g=np.empty((192,16),"<f4")
        for i in range(192):
            stripe=fp32(np.concatenate((c,w))[:,16*i:16*(i+1)])
            lib.c26_vc_extension(1,address(stripe),address(y))
            g[i]=y[8]
        reference=silu(np.sum(fp32(c.T)*fp32(w.T),axis=1))
        fixture(out,f"l0-conv-{part}",macro(ext,"q35_conv_silu",True),
                dict(enumerate(np.concatenate((c,w)))),{8:reference},{8:g.ravel()},h0)

    pref=f"{PREFIX}layers.3.self_attn."
    q,_=np.split(model.lin(pref+"q_proj",x3["normalized"]).reshape(8,512),2,axis=-1)
    k=model.lin(pref+"k_proj",x3["normalized"]).reshape(2,256)
    for label,v in (("q",q),("k",k)):
        v=fp32(model.norm(pref+label+"_norm",v))
        expected=model.rope(v,1)
        if label=="q" and expected.tobytes()!=x3["query"].tobytes():
            raise ValueError("real RoPE position or checkpoint mismatch")
        u,w=(fp32(z.ravel()) for z in np.split(v[:,:model.rdim],2,axis=-1))
        theta=fp32(np.tile(model.inv,len(v)))
        ug,wg=np.zeros_like(u),np.zeros_like(w)
        for i in range(0,len(u),16):
            lib.c26_rope(*(address(y[i:]) for y in (u,w,theta,ug,wg)))
        eu,ew=np.split(expected[:,:model.rdim],2,axis=-1)
        fixture(out,f"l3-rope-{label}",macro(ROOT/"firmware/gen2_npc/vc_wave2b.vcs","rope",True),
                {0:u,1:w,2:theta},{3:eu.ravel(),4:ew.ravel()},{3:ug,4:wg},h3)


def ulp(a,b):
    def order(x):
        u=x.view("<u4")
        return np.where(u>>31,~u,u ^ 0x80000000).astype(np.int64)
    return int(np.max(np.abs(order(a)-order(b))))


def compare(fixture,trace,result):
    meta=json.loads((fixture/"case.json").read_bytes())
    got={}
    for row in trace.read_text().splitlines():
        slot,index,bits=row.split()
        rows=got.setdefault(slot,{})
        pos=int(index)
        if pos in rows:
            raise ValueError("duplicate VC output")
        rows[pos]=bytes.fromhex(bits)[::-1]
    if set(got)!=set(meta["slots"]):
        raise ValueError("wrong VC output slot set")
    measures=[]
    for slot,rows in sorted(got.items()):
        if sorted(rows)!=list(range(meta["slots"][slot])):
            raise ValueError("missing/noncontiguous VC output rows")
        actual=np.frombuffer(b"".join(rows[i] for i in sorted(rows)),"<f4")
        cpu=(fixture/f"cpu-slot{slot}.bin").read_bytes()
        oracle=(fixture/f"vc-oracle-slot{slot}.bin").read_bytes()
        if actual.tobytes()!=oracle:
            raise AssertionError(f"frozen VC and independent Wave2 C oracle differ in slot {slot}")
        r=np.frombuffer(cpu,"<f4")
        residue=np.abs(actual.astype(float)-r.astype(float))
        mismatch=np.count_nonzero(actual.view("<u4")!=r.view("<u4"))
        measures.append(dict(slot=int(slot),values=len(r),mismatch=int(mismatch),max_abs=float(residue.max()),
                             max_ulp=ulp(actual,r),frozen_oracle_exact=True,model_cpu_exact=mismatch==0))
    result.write_text(json.dumps(dict(case=meta["name"],measurements=measures),indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    prep=sub.add_parser("prepare")
    for name in ("c30","c26","c28","projection_lib","oracle_lib","out"):
        prep.add_argument(name,type=Path)
    check=sub.add_parser("compare")
    for name in ("fixture","trace","result"):
        check.add_argument(name,type=Path)
    a=vars(p.parse_args())
    cmd=a.pop("command")
    (prepare if cmd=="prepare" else compare)(**a)


if __name__=="__main__":
    main()
