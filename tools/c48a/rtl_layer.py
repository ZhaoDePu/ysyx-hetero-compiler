"""Issue the official MTP layer on unchanged P5 from prepacked FC activations."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import struct

import numpy as np

from tools.c26.reference import State
from tools.c32.model import AuditedDense, Wave2
from tools.c34.kv import encode
from tools.c42.wimage import align_length
from tools.c43.abi import Descriptor, HEADER, NULL, SRAM, TENSOR, WIRE
from tools.c44.aux_dir import AUX_HEAD, AUX_MAGIC, ENTRY, PAYLOAD_START
from tools.c48a.rtl_vectors import export, quant, windows


def aux(model):
    h=model.c["hidden_size"]
    ffn=model.c["intermediate_size"]
    page=bytearray(AUX_HEAD.pack(AUX_MAGIC,24,64,h,ffn,8,2,256,16,64,128,1e-6,
                                 model.c["rope_parameters"]["rope_theta"],0,0))
    page.extend(bytes(PAYLOAD_START-len(page)))

    def put(name):
        page.extend(bytes(align_length(len(page),64)))
        i=len(page)
        gamma=model.w.auxiliary(name+".weight")+np.float32(1)
        page.extend(gamma.astype("<f4").tobytes())
        return i

    l="mtp.layers.0."
    entry=[1,put(l+"input_layernorm"),put(l+"post_attention_layernorm"),
           put(l+"self_attn.q_norm"),put(l+"self_attn.k_norm"),
           NULL,NULL,NULL,NULL,0,1024,h*4,0,0,0,0]
    ENTRY.pack_into(page,64,*entry)
    final=[2,put("mtp.norm"),*([NULL]*8),0,h*4,0,0,0,0]
    ENTRY.pack_into(page,64+24*64,*final)
    return page


def compile_layer(meta, width, head_offset, meta_offset, hot):
    def blk(n):
        return SRAM[n][0]//64 if n else 0

    body={key:r for key,r in meta["body"].items() if "meta_offset" in r}
    matrices=[tuple(x[k] for k in ("weight_offset","meta_offset","n","k")) for x in body.values()]
    ids={key:i for i,key in enumerate(body)}
    h=meta["heads"][str(width)]["k"]
    head_no=len(matrices)
    matrices.append((head_offset,meta_offset,width,h))
    schedule=[]

    def cmd(op,sub,n,k,src,other,dst,epi=0,mat=NULL,layer=0,aux_id=0):
        i=len(schedule)
        prefix=int(hot and op in (4,6))
        schedule.append(Descriptor(op,sub,layer,(i%16 if op!=6 else 0),1,
             (1<<((i-1)%16)) if i else 0,epi,2*prefix,prefix,n,k,mat,NULL,blk(src),blk(other),blk(dst),aux_id))

    def proj(name, dst, src="a8", other=None, epi=0):
        key="mtp."+name+".weight"
        entry=body[key]
        cmd(1,0,entry["n"],entry["k"],src,other,dst,epi,ids[key])

    proj("fc","hidden")
    cmd(3,1,h,0,"hidden",None,"a8",4)
    l="layers.0."
    proj(l+"self_attn.q_proj","qkv")
    proj(l+"self_attn.k_proj","key")
    proj(l+"self_attn.v_proj","value")
    cmd(3,4,h,0,"qkv","key","vector_workspace")
    cmd(4,0,8,1+int(hot),"vector_workspace","value","a8",20)
    proj(l+"self_attn.o_proj","residual",other="hidden",epi=3)
    cmd(3,1,h,0,"residual",None,"a8",4)
    proj(l+"mlp.gate_proj","gate")
    proj(l+"mlp.up_proj","ffn_a8",other="gate",epi=12)
    proj(l+"mlp.down_proj","hidden","ffn_a8","residual",1)
    cmd(3,1,h,0,"hidden",None,"a8",4,layer=255,aux_id=24)
    cmd(5,0,width,h,"a8",None,"top",32,head_no,255,0xffff)
    cmd(6,0,0,0,"top",None,None,layer=255,aux_id=0xffff)
    header=HEADER.pack(0x00030002434d3347,len(schedule),len(matrices),64,64+len(schedule)*32,
                       0,0,1,1,0,0,0,0,0,0)
    return header+b"".join(WIRE.pack(*d.words()) for d in schedule)+b"".join(TENSOR.pack(*m) for m in matrices)


def run(a):
    a.out.mkdir()
    meta=json.loads((a.pack/"image.json").read_bytes())
    fc_seed=np.fromfile(a.trace/"fc_input.f32.bin","<f4")
    weight=AuditedDense(a.source,a.weights,a.lib/"native.so")
    model=Wave2(weight,a.lib/"wave.so")
    width=a.width
    ids=np.fromfile(a.pack/f"{width}/global-id.u32","<u4")
    fc=model.lin("mtp.fc",fc_seed)
    test=State()
    history=expected=None
    if a.hot:
        normalized=model.norm("mtp.layers.0.input_layernorm",fc)
        key=model.lin("mtp.layers.0.self_attn.k_proj",normalized).reshape(2,256)
        key=model.norm("mtp.layers.0.self_attn.k_norm",key)
        value=model.lin("mtp.layers.0.self_attn.v_proj",normalized).reshape(2,256)
        history,_=encode((*model.rope(key,0),*value))
        expected,_=encode((*model.rope(key,1),*value))
        model.layer("mtp.layers.0.",fc,test,"full_attention")
        test.pos=1
    before_final=model.layer("mtp.layers.0.",fc,test,"full_attention")
    output=model.norm("mtp.norm",before_final)
    all_scores=model.lin("model.language_model.embed_tokens",output)
    logits=(all_scores[ids]*np.float32(65536)).astype("<i4")
    # Verify that the pre-FC materialization is exactly the official normalized input.
    assert np.array_equal(fc_seed,np.concatenate([np.fromfile(a.trace/(r+".bin"),"<f4")
                                  for r in ("pre_fc_embedding","pre_fc_hidden")]))
    w=(a.pack/"body.w4").read_bytes()
    md=(a.pack/"body.meta").read_bytes()
    assert len(w)%4096==0 and len(md)%64==0
    data=a.pack/str(width)
    program=compile_layer(meta,width,len(w),len(md),a.hot)
    (a.out/"case.g3mc.bin").write_bytes(program)
    tcm=a.tcm.read_bytes()
    export(a.out/"tcm.hex",program.ljust(0x3280,b"\0")+tcm[0x3280:])
    abi=aux(model)
    (a.out/"aux.bin").write_bytes(abi)
    base=0x800000000 if a.high else 0x40000000
    bases=(base,base+0x5000000,*(base+0x6000000+i*0x100000 for i in range(5)))
    (a.out/"bases.hex").write_text("".join(f"{x:016x}\n" for x in bases))
    inputs=[(bases[0],w+(data/"head.w4").read_bytes()),
            (bases[1],md+(data/"head.meta").read_bytes()),(bases[2],abi)]
    write=1
    if a.hot:
        inputs.append((bases[5],history))
        (a.out/"write-ranges.hex").write_text(f"{bases[6]+1088:016x}{len(expected):08x}{0:08x}\n")
        export(a.out/"write-beats.hex",expected,16)
        (a.out/"kv8-active.bin").write_bytes(history)
        (a.out/"kv8-shadow-golden.bin").write_bytes(expected)
        write=len(expected)//16
    read=windows(a.out,inputs)
    lib=ct.CDLL(str(a.lib/"gen3.so"))
    activation=quant(fc_seed,lib)
    export(a.out/"a8.hex",activation)
    export(a.out/"input.hex",bytes(fc.nbytes))
    export(a.out/"hidden.hex",before_final.tobytes())
    export(a.out/"logits.hex",logits.tobytes())
    best=int(logits.argmax())
    score=int(logits[best])&0xffffffff
    export(a.out/"slots.hex",struct.pack("<4I",best,score,0xffffffff,0))
    (a.out/"case.hex").write_text("".join(f"{x:08x}\n" for x in (len(inputs),read,int(a.hot),write,fc.size,int(a.hot),int(a.hot),int(a.hot),0,1,best,score,0,1)))
    (a.out/"audit.hex").write_text("".join(f"{x:08x}\n" for x in (102,width,len(activation)//4)))
    print(json.dumps({"commands":15,"read_beats":read,"shortlist":width,"top1_local":best,
                      "top1_global":int(ids[best]),"history":int(a.hot),"host_prepared_fc_a8":True}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("source","weights","lib","pack","trace","tcm","out"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--width",type=int,default=16384)
    p.add_argument("--high",action="store_true")
    p.add_argument("--hot",action="store_true")
    run(p.parse_args())
