"""Bind the shipping repair program and compact history to the P5-M2 bench."""
import argparse
import ctypes as ct
from dataclasses import replace
from pathlib import Path
import struct

import numpy as np

from tools.c26.reference import State
from tools.c32.model import AuditedDense, Wave2
from tools.c36.speculation import fork
from tools.c43.abi import TENSOR
from tools.c48b.program import encode, split
from tools.c48b.repair_probe import update
from tools.c48a.rtl_vectors import export, quant, windows


def adapt(text):
    replacements = {
        "wr(BOND+40'(1792*64+4*n),embedding_fp[n]);":
        "wr(BOND+40'(($test$plusargs(\"companion\") ? 768 : 1792)*64+4*n),embedding_fp[n]);",
        "if(got!==tap_fp[i])":
        "if(!$test$plusargs(\"companion\") && got!==tap_fp[i])",
        '$display("PASS MTP_PREP A8+scales=%0d B and RMS_F32_TAP=%0d B",4*audit_case[2],4*setup[4]);':
        '''if($test$plusargs("companion"))
                $display("PASS C48C native PREP and companion KV8");
            else
                $display("PASS MTP_PREP A8+scales=%0d B and RMS_F32_TAP=%0d B",4*audit_case[2],4*setup[4]);''',
    }
    for old,new in replacements.items():
        if text.count(old)!=1:
            raise ValueError("unexpected signed fixture")
        text=text.replace(old,new)
    return text


def write_case(a, label, pos, emb, hidden, prepack, old, native, scores=None):
    folder = a.out/(f"{label}-pos{pos}" if pos<2047 else "repair-tail")
    folder.mkdir(parents=True,exist_ok=True)
    template=(a.images/f"{label}.g3mc.bin").read_bytes()
    header, commands, matrices=split(template)
    # Match g44_companion: SEQ_POS is absolute, K is history + 1.
    commands=[replace(c,k=pos) if c.opcode==4 else c for c in commands]
    plan=encode(header,commands,matrices)
    (folder/"program.g3mc.bin").write_bytes(plan)
    original=a.tcm.read_bytes()
    export(folder/"tcm.hex",plan.ljust(0x3280,b"\0")+original[0x3280:])
    for name in ("input.hex","hidden.hex","tap-gold.hex"):
        export(folder/name,bytes(hidden.nbytes))
    export(folder/"embedding-f32.hex",emb.tobytes())
    export(folder/"hidden-f32.hex",hidden.tobytes())
    export(folder/"a8.hex",prepack)
    base=0x800000000 if a.high else 0x40000000
    bases=(base,base+0x5000000,*(base+0x6000000+i*0x400000 for i in range(5)))
    (folder/"bases.hex").write_text("".join(f"{x:016x}\n" for x in bases))
    entries=list(TENSOR.iter_unpack(matrices))
    w_end=meta_end=0
    for command in commands:
        if command.opcode not in (1,5):
            continue
        weight,meta,n,k=entries[command.mat0]
        w_end=max(w_end,weight+n*k//2)
        meta_end=max(meta_end,meta+(n//16)*(k//64)*40)
    with (a.images/"draft.w4").open("rb") as weights, (a.images/"draft.meta").open("rb") as meta:
        payload=[(bases[0],weights.read(w_end)),(bases[1],meta.read(meta_end)),
                 (bases[2],(a.images/"draft-ctx2048.aux").read_bytes())]
    if old:
        payload.append((bases[5],old))
    n=windows(folder,payload)
    (folder/"write-ranges.hex").write_text(
        f"{bases[6]+pos*1088:016x}{len(native):08x}{0:08x}\n")
    export(folder/"write-beats.hex",native,16)
    best=score=0
    if scores is not None:
        logits=(scores*np.float32(65536)).astype("<i4")
        best=int(logits.argmax())
        score=int(logits[best])&0xffffffff
        export(folder/"logits.hex",logits.tobytes())
        export(folder/"slots.hex",struct.pack("<4I",best,score,0xffffffff,0))
    values=(len(payload),n,1,68,len(hidden),pos,pos-1,1,0,int(scores is not None),best,score,0,1)
    (folder/"case.hex").write_text("".join(f"{x:08x}\n" for x in values))
    (folder/"audit.hex").write_text("".join(f"{x:08x}\n" for x in (102,16384,len(prepack)//4)))


def make(a):
    model=Wave2(AuditedDense(a.source,a.weights,a.lib/"native.so"),a.lib/"wave.so")
    quant_lib=ct.CDLL(str(a.lib/"gen3.so"))

    def prepare(token, hidden):
        emb=model.w.embed(token)
        normed=np.concatenate((model.norm("mtp.pre_fc_norm_embedding",emb),
                               model.norm("mtp.pre_fc_norm_hidden",hidden)))
        return emb,quant(normed,quant_lib)

    target=State()
    h,_=model.step(248044,target,False)
    if a.tail:
        pos=2047
        token=198
        emb,prepack=prepare(token,h)
        native,_=update(model,token,h,pos)
        sample=(a.vectors/"pos-1.kv8").read_bytes()
        write_case(a,"repair",pos,emb,h,prepack,sample*(pos-1),native)
        return
    cache=State()
    cache.pos=1
    golden=[]
    shortlist=np.fromfile(a.images/"global-id.u32","<u4")
    for pos,token in enumerate((198,13,314),1):
        assert h.tobytes()==(a.vectors/f"pos-{pos}.hidden.f32").read_bytes()
        emb,prepack=prepare(token,h)
        assert emb.tobytes()==(a.vectors/f"pos-{pos}.embedding.f32").read_bytes()
        trial=fork(cache)
        _,scores=model.draft(token,h,trial)
        old=b"".join(golden)
        native=(a.vectors/f"pos-{pos}.kv8").read_bytes()
        write_case(a,"repair",pos,emb,h,prepack,old,native)
        if pos in (1,3):
            write_case(a,"draft",pos,emb,h,prepack,old,native,scores[shortlist])
        golden.append(native)
        cache=trial
        h,_=model.step(token,target,False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","weights","lib","vectors","images","out","tcm","bench","adapted"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--high",action="store_true")
    p.add_argument("--tail",action="store_true")
    a=p.parse_args()
    a.adapted.write_text(adapt(a.bench.read_text()))
    make(a)
