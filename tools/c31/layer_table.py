
"""Compact, read-only 24-layer weight/state directory for native W4+zp."""
import argparse
import json
from pathlib import Path
import struct

from tools.c28.decode import architecture
from tools.c30.pack import BASE, POOLS

MAGIC=b"C31L"
HEADER=struct.Struct("<4sHH14I")
LAYER=struct.Struct("<BB6H2x")
MATRIX=struct.Struct("<IIIHBB")
AUX=struct.Struct("<II")
WINDOW=65536

PREFIX="model.language_model."
LIN=("linear_attn.in_proj_a","linear_attn.in_proj_b","linear_attn.in_proj_qkv",
     "linear_attn.in_proj_z","linear_attn.out_proj")
ATTN=("self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj")
FFN=("mlp.gate_proj","mlp.up_proj","mlp.down_proj")
NORMS=("input_layernorm.weight","post_attention_layernorm.weight")
LINEAR_AUX=("linear_attn.A_log","linear_attn.dt_bias","linear_attn.conv1d.weight","linear_attn.norm.weight")
ATTN_AUX=("self_attn.q_norm.weight","self_attn.k_norm.weight")


def table(model,config,context):
    kinds=architecture(config)
    name=model["model"]
    if name!=("0.8B" if config["hidden_size"]==1024 else "2B") or model["schema"]!="C30Gen21Dense/1":
        raise ValueError("model pack and checkpoint config disagree")
    if model["physical_base"]!=BASE or model["format"]!=1:
        raise ValueError("C31 contract expects native W4+zp high DDR")
    pool=next(p for p in model["contexts"] if p["context"]==context)
    if pool["peak_bytes"]>POOLS[name]:
        raise ValueError("pool does not fit")
    ranges=pool["spans"]
    for a,b in ranges.values():
        if a%4096 or not 0<=a<b<=pool["peak_bytes"]:
            raise ValueError("unaligned pool")
    pairs=sorted(ranges.values())
    if any(hi>nlo for (_,hi),(nlo,_) in zip(pairs,pairs[1:])):
        raise ValueError("overlapping pool")
    layers,mat,aux=[],[],[]
    names_m=set()
    names_a=set()

    def matrix(key):
        if key in names_m:
            raise ValueError("duplicate matrix")
        names_m.add(key)
        m=model["matrices"][key]
        addr,n,k,g=m["offset"],m["rows"],m["cols"],m["group"]
        nbytes=m["end"]-addr
        if (g,m["wire"])!=(64,2) or k%g or addr%4096 or not 4096<=addr<m["end"]<=model["bytes"]:
            raise ValueError(f"bad native W4 matrix {key}")
        if nbytes!=((n+31)//32)*(k//g)*(g*16+128):
            raise ValueError(f"native W4 window mismatch {key}")
        mat.append((key,addr,nbytes,n,k,g,m["wire"]))

    def auxiliary(key):
        if key in names_a:
            raise ValueError("duplicate auxiliary tensor")
        names_a.add(key)
        m=model["extras"][key]
        if m["offset"]%64 or not 0<=m["offset"]<m["end"]<=model["bytes"]:
            raise ValueError(f"bad auxiliary tensor {key}")
        aux.append((key,m["offset"],m["end"]-m["offset"]))

    def layer(index,kind,prefix,matrix_keys,aux_keys,state_slot):
        mo,ao=len(mat),len(aux)
        for k in matrix_keys:
            matrix(prefix+k+".weight")
        for k in aux_keys:
            auxiliary(prefix+k)
        layers.append((index,kind,mo,len(mat)-mo,ao,len(aux)-ao,state_slot,0))

    linear_idx=att_idx=0
    for i,kind in enumerate(kinds):
        is_linear=kind=="linear_attention"
        prefix=f"{PREFIX}layers.{i}."
        layer(i,0 if is_linear else 1,prefix,(LIN if is_linear else ATTN)+FFN,
              NORMS+(LINEAR_AUX if is_linear else ATTN_AUX),linear_idx if is_linear else att_idx)
        linear_idx+=is_linear
        att_idx+=not is_linear

    head=len(mat)
    final_norm=len(aux)
    matrix(PREFIX+"embed_tokens.weight")
    auxiliary(PREFIX+"norm.weight")
    mtp_fc=len(mat)
    matrix("mtp.fc.weight")
    for key in ("mtp.pre_fc_norm_embedding.weight","mtp.pre_fc_norm_hidden.weight","mtp.norm.weight"):
        auxiliary(key)
    layer(24,2,"mtp.layers.0.",ATTN+FFN,NORMS+ATTN_AUX,0)
    if names_m!=set(model["matrices"]) or names_a!=set(model["extras"]):
        raise ValueError(f"unclassified metadata: {set(model['matrices'])-names_m}, {set(model['extras'])-names_a}")
    windows=[(lo,min(lo+WINDOW,config["vocab_size"])) for lo in range(0,config["vocab_size"],WINDOW)]
    if len(windows)!=4:
        raise ValueError("wrong 16-bit Top1 vocabulary window count")
    lb=b"".join(LAYER.pack(*row) for row in layers)
    mb=b"".join(MATRIX.pack(*x[1:]) for x in mat)
    ab=b"".join(AUX.pack(*x[1:]) for x in aux)
    wb=b"".join(struct.pack("<II",*w) for w in windows)
    ends=(HEADER.size,HEADER.size+len(lb),HEADER.size+len(lb)+len(mb),HEADER.size+len(lb)+len(mb)+len(ab))
    blob=HEADER.pack(MAGIC,1,len(layers),*ends,config["hidden_size"],config["intermediate_size"],
                     config["vocab_size"],context,len(mat),len(aux),head,mtp_fc,final_norm,pool["peak_bytes"])
    blob+=lb+mb+ab+wb
    if len(blob)>16384-6144:
        raise ValueError("directory exceeds 16KiB after reserving 6KiB for executable code")
    return blob,dict(schema="C31L/1",model=name,context=context,target_layers=24,draft_layers=1,
                     params_bytes=len(blob),projection_records=len(mat),aux_records=len(aux),ranges=ranges,
                     peak_bytes=pool["peak_bytes"],layer_records=layers,projection_records_order=[r[0] for r in mat],
                     aux_records_order=[r[0] for r in aux],top1_windows=windows,pool_base=BASE,
                     complete_executable_model_firmware=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("config",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--context",choices=(128,2048),type=int,default=2048)
    a=p.parse_args()
    cfg=json.loads(a.config.read_bytes())
    blob,m=table(json.loads(a.model.read_bytes()),cfg.get("text_config",cfg),a.context)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.with_suffix(".bin").write_bytes(blob)
    a.out.with_suffix(".json").write_text(json.dumps(m,indent=2)+"\n")


if __name__=="__main__":
    main()
