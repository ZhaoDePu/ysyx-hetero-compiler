"""Generate the frozen Gen3 v3.2 auxiliary directory and persistent bank layout."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np

from tools.c43.abi import SRAM, NULL

AUX_MAGIC=0x0003000258554133
AUX_HEAD=struct.Struct("<Q10I2f2I")
ENTRY=struct.Struct("<16I")
DN_BYTES=16*128*128*4
CONV_BYTES=6144*3*4
KV_RECORD=1088
LAYERS=24
PAYLOAD_START=64+25*64
PREFIX="model.language_model."


def align(n,a):
    return (n+a-1)//a*a


def make(config, manifest, raw, max_ctx):
    c=config["text_config"]
    h,ffn=c["hidden_size"],c["intermediate_size"]
    rope=c["rope_parameters"]
    if (h,ffn) not in ((1024,3584),(2048,6144)) or not 1<=max_ctx<=32768:
        raise ValueError("unsupported Gen3 model or context")
    dims=(c["num_attention_heads"],c["num_key_value_heads"],c["head_dim"],
          c["linear_num_value_heads"],int(rope["partial_rotary_factor"]*c["head_dim"]))
    if dims!=(8,2,256,16,64) or c["num_hidden_layers"]!=24 or c["linear_conv_kernel_dim"]!=4:
        raise ValueError("unsupported Gen3 head or convolution geometry")
    if sha256(raw).hexdigest()!=manifest["files"]["aux.bin"]["sha256"]:
        raise ValueError("C42 auxiliary source mismatch")
    w=AUX_HEAD.pack(AUX_MAGIC,24,64,h,ffn,*dims,max_ctx,c["rms_norm_eps"],rope["rope_theta"],0,0)
    page=bytearray(w+bytes(PAYLOAD_START-64))
    entries=[]
    dn_idx=kv_idx=0

    def copy(name, expected, plus_one=False):
        z=manifest["aux"][name]
        lo=z["offset"]
        data=raw[lo:lo+z["bytes"]]
        if len(data)!=expected:
            raise ValueError(f"unexpected shape: {name}")
        if plus_one:
            # Effective gamma used by C41; DeltaNet gated gamma is already effective.
            data=(np.frombuffer(data,dtype="<f4")+np.float32(1)).astype("<f4").tobytes()
        page.extend(bytes(align(len(page),64)-len(page)))
        off=len(page)
        page.extend(data)
        return off

    for layer in range(25):
        if layer==24:
            row=[2,copy(PREFIX+"norm.weight",h*4,True),NULL,*([NULL]*7),0,h*4,0,0,0,0]
        else:
            prefix=f"{PREFIX}layers.{layer}."
            inp=copy(prefix+"input_layernorm.weight",h*4,True)
            post=copy(prefix+"post_attention_layernorm.weight",h*4,True)
            if c["layer_types"][layer]=="linear_attention":
                p=prefix+"linear_attn."
                a=copy(p+"conv1d.weight",6144*4*4)
                b=copy(p+"A_log",64)
                d=copy(p+"dt_bias",64)
                g=copy(p+"norm.weight",128*4)
                state=dn_idx*(DN_BYTES+CONV_BYTES)
                dn_idx+=1
                row=[0,inp,post,a,b,d,g,state,state+DN_BYTES,NULL,6144*4*4,h*4,0,0,0,0]
            else:
                p=prefix+"self_attn."
                a=copy(p+"q_norm.weight",1024,True)
                b=copy(p+"k_norm.weight",1024,True)
                row=[1,inp,post,a,b,NULL,NULL,NULL,NULL,kv_idx*max_ctx*KV_RECORD,
                     1024,h*4,0,0,0,0]
                kv_idx+=1
        ENTRY.pack_into(page,64+layer*64,*row)
        entries.append(row)
    if dn_idx!=18 or kv_idx!=6:
        raise ValueError("unexpected layer types")
    info={"layers":entries,"max_ctx":max_ctx,"sram_bytes":SRAM,
          "vector_workspace_bytes":{"dn_q":0,"dn_k":16384,"dn_v":32768,"dn_alpha":65536,
                                    "dn_beta":69632,"gqa_q_norm":0,"gqa_k_norm":32768},
          "state_bank_bytes":align(dn_idx*(DN_BYTES+CONV_BYTES),4096),
          "kv_bank_bytes":align(kv_idx*max_ctx*KV_RECORD,4096),"kv_record_bytes":KV_RECORD,
          "rms_parameters":"effective gamma (1 + checkpoint weight except gated RMS)",
          "dn_a_log":"raw checkpoint FP32","conv_state":"three history planes [3, 6144] FP32"}
    validate(page,info)
    return bytes(page),info


def validate(page,info):
    if len(page)<PAYLOAD_START or AUX_HEAD.unpack_from(page)[0]!=AUX_MAGIC:
        raise ValueError("auxiliary header")
    spans=[]
    for i,row in enumerate(info["layers"]):
        if tuple(row)!=ENTRY.unpack_from(page,64+i*64) or any(row[12:]):
            raise ValueError("auxiliary directory entry")
        t,inp,post,a,b,c,d,dn,conv,kv,abytes,normbytes,*_=row
        expected={1:normbytes,2:normbytes,3:abytes,
                  4:64 if t==0 else 1024,5:64,6:512}
        for key,n in expected.items():
            offset=row[key]
            if offset!=NULL:
                if offset%64 or offset<PAYLOAD_START or not n or offset+n>len(page):
                    raise ValueError("auxiliary payload bounds")
                spans.append((offset,offset+n))
        if t==0 and (dn%64 or conv!=dn+DN_BYTES or conv+CONV_BYTES>info["state_bank_bytes"] or kv!=NULL):
            raise ValueError("DeltaNet/Conv state bounds")
        if t==1 and (dn!=NULL or conv!=NULL or kv%64 or
                     kv+info["max_ctx"]*KV_RECORD>info["kv_bank_bytes"]):
            raise ValueError("KV bank bounds")
    if any(end>beg for (_,end),(beg,_) in zip(sorted(spans),sorted(spans)[1:])):
        raise ValueError("auxiliary payload overlaps")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("config",type=Path)
    p.add_argument("wimage",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--max-ctx",type=int,default=128)
    a=p.parse_args()
    out,desc=make(json.loads(a.config.read_bytes()),json.loads((a.wimage/"wimage.json").read_bytes()),
                  (a.wimage/"aux.bin").read_bytes(),a.max_ctx)
    a.output.write_bytes(out)
    a.output.with_suffix(".json").write_text(json.dumps(desc,indent=2)+"\n")


if __name__=="__main__":
    main()
