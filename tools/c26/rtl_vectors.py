"""Generate real-weight DN state / RoPE and dual-TC projection tile fixtures."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import numpy as np
from tools.c25.real_tile_fixture import make
from tools.c25.stage_tile import read_tile
from tools.c26.reference import Model,State,Weight,PREFIX
from tools.vc_asm import assemble
import struct


def encode(x):
    return np.ascontiguousarray(x,dtype="<u4").tobytes()[::-1].hex()


def bits(x):
    return np.ascontiguousarray(x,dtype="<f4").view("<u4")


def inject(template,initial,vc_a,vc_b):
    """Keep exactly the upstream fixture layout, replacing DN #0 and RoPE #8."""
    tokens=template.read_text().split()
    index=0
    datasets=[]
    for record in range(16):
        a,b,c=(int(x,16) for x in tokens[index:index+3])
        length=3+8+16*(c+1)*3+1
        data=tokens[index:index+length]
        if record in (0,8):
            if record==0:
                data[3:11]=[encode(x) for x in initial]
                values,outputs=vc_a
            else:
                if a!=6:
                    raise ValueError("version drift in upstream RoPE fixture")
                values,outputs=vc_b
            for (slot,beat),value in values.items():
                data[11+(slot*(c+1)+beat)*3]=encode(value)
            for (slot,beat),value in outputs.items():
                p=11+(slot*(c+1)+beat)*3
                if data[p+1]!="1":
                    raise ValueError("unexpected VC output slot")
                data[p+2]=encode(value)
        datasets.extend(data)
        index+=length
    if index!=len(tokens):
        raise ValueError("malformed official fixture")
    return "\n".join(datasets)+"\n"


def ptr(x):
    return x.ctypes.data


def capture(a):
    import ctypes
    lib=ctypes.CDLL(str(a.oracle))
    lib.c26_dn.argtypes=[ct.c_void_p]*3+[ct.c_uint32]*3+[ct.c_void_p]
    lib.c26_rope.argtypes=[ct.c_void_p]*5
    w=Weight(a.source,a.pack,a.library)
    model=Model(w)
    st=State()
    act={}
    model.step(248045,st,False)
    h,_=model.step(872,st,False,act)
    dn=act["0"]
    row=bits(dn["state_before"][0,:,0]).copy()
    k,q=bits(dn["key"][0]),bits(dn["query"][0])
    scalars=[int(bits([dn["alpha"][0]])[0]),int(bits([dn["beta"][0]])[0]),int(bits([dn["value"][0,0]])[0])]
    # Value is head/channel 0, the first element of the selected state row.
    output=np.zeros(16,np.uint32)
    cx=row.copy()
    lib.c26_dn(ptr(cx),ptr(k),ptr(q),*scalars,ptr(output))
    values={(slot,j):vv[j*16:(j+1)*16] for slot,vv in ((3,k),(4,q)) for j in range(8)}
    for slot,value in enumerate(scalars):
        vec=np.zeros(16,np.uint32)
        vec[0]=value
        values[slot,0]=vec
    outputs={(6,j):cx[j*16:(j+1)*16] for j in range(8)}
    outputs[5,0]=output
    att=act["3"]
    layer=PREFIX+"layers.3.self_attn."
    rawq=model.lin(layer+"q_proj",att["normalized"]).reshape(model.h,2*model.d)[:,:model.d]
    full=model.norm(layer+"q_norm",rawq)[0]
    x,y,t=bits(full[:16]),bits(full[32:48]),bits(model.inv[:16])
    u,v=np.zeros(16,np.uint32),np.zeros(16,np.uint32)
    lib.c26_rope(ptr(x),ptr(y),ptr(t),ptr(u),ptr(v))
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"vc_macro.vec").write_text(inject(a.template,row.reshape(8,16),(values,outputs),
                                          ({(0,0):x,(1,0):y,(2,0):t},{(3,0):u,(4,0):v})))
    metadata=dict(prompt_ids=[248045,872],decode_position=1,real_dn_head=0,real_dn_output_row=0,
                  dn_cpu_ulp_abs=float(abs(output[:1].view("<f4")[0]-dn["dn"][0,0])),
                  real_rope_heads=1,rope_lanes=16,
                  hardware_arithmetic="Wave2B fixed tree, SFU polynomial, non-FMA")
    (a.out/"provenance.json").write_text(json.dumps(metadata,indent=2)+"\n")

    code,entries=assemble(Path("tools/c26/q35_vc.vcs").read_text())
    lib.c26_vc_extension.argtypes=[ct.c_uint,ct.c_void_p,ct.c_void_p]
    for mode,(name,entry) in enumerate(entries.items()):
        folder=a.out/"extensions"/name
        folder.mkdir(parents=True,exist_ok=True)
        inputs=np.zeros((9,16),dtype="<u4")
        if mode==0:
            inputs[:4]=np.stack([bits(dn[k]) for k in ("a0","decay_bias","neg_a","b0")])
        elif mode==1:
            inputs[:8]=bits(np.concatenate((dn["conv"][:16],dn["conv_weight"][:16]),axis=1).T)
        else:
            inputs[0]=bits(dn["dn"][0,:16])
            inputs[1]=bits(w.auxiliary(PREFIX+"layers.0.linear_attn.norm.weight")[:16])
        outputs=np.zeros_like(inputs)
        lib.c26_vc_extension(mode,ptr(inputs),ptr(outputs))
        (folder/"input.hex").write_text("\n".join(map(encode,inputs))+"\n")
        (folder/"output.hex").write_text("\n".join(map(encode,outputs))+"\n")
        (folder/"ucode.hex").write_text("".join(f"{word:08x}\n" for (word,) in struct.iter_unpack("<I",code)))
        (folder/"mode.txt").write_text(f"{mode} {entry}\n")
    names=[PREFIX+"layers.0.linear_attn.in_proj_qkv.weight",
           PREFIX+"layers.3.self_attn.q_proj.weight","mtp.fc.weight"]
    for key in names:
        m=w.meta["matrices"][key]
        case=a.out/key
        case.mkdir(exist_ok=True)
        fixture=read_tile(a.pack,m,w.meta["format"],min(4,m["columns"]//m["group"]-1),32,2,4)
        for name in ("panels","scales","zeros"):
            (case/f"{name}.bin").write_bytes(fixture[name])
        (case/"format.json").write_text(json.dumps(fixture["metadata"],indent=2)+"\n")
        make(case)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","pack","library","oracle","template","out"):
        p.add_argument("--"+k,type=Path,required=True)
    capture(p.parse_args())
