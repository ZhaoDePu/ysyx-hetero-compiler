"""Isolate C43 macro subgraphs and export byte-exact C41 layer replay fixtures."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import struct

import numpy as np

from tools.c43.abi import HEADER, HNAME, MAGIC, TENSOR, WIRE, unpack_program
from tools.c44.aux_dir import KV_RECORD


def layer_program(data, layer, pos):
    h,ops,tensors=unpack_program(data)
    active=[d for d in ops[:-1] if d.layer==layer]
    if not active:
        raise ValueError("unknown layer")
    last=replace(ops[-1],src0=0 if layer!=255 else ops[-1].src0)
    prefix=[]
    for index,d in enumerate(active+[last]):
        updated=replace(d,prod=index%16 if d.opcode!=6 else 0,
                        waits=0 if index==0 else 1<<((index-1)%16))
        if d.opcode==2 and pos==0:
            updated=replace(updated,subop=1,flags=d.flags|4)
        if d.opcode==4:
            updated=replace(updated,k=pos+1)
        prefix.append(updated)
    h.update(desc_count=len(prefix),matrix_table_offset=64+32*len(prefix))
    out=HEADER.pack(MAGIC,*(h[name] for name in HNAME))
    out+=b"".join(WIRE.pack(*d.words()) for d in prefix)
    out+=b"".join(TENSOR.pack(*t) for t in tensors)
    unpack_program(out)
    return out


def as_float(data):
    return np.ascontiguousarray(data,dtype="<f4").tobytes()


def make(source, dest, model):
    from shutil import copy2
    model_data=dest/model
    h=json.loads((model_data/f"aux-{model}.json").read_bytes())
    program=(model_data/"dual-m1.g3mc.bin").read_bytes()
    src=source/model
    for pos in (0,1):
        for layer in (0,3,255):
            label="FINAL" if layer==255 else f"L{layer:02d}"
            case=model_data/f"{label}-pos{pos}"
            case.mkdir()
            case.joinpath("case.g3mc.bin").write_bytes(layer_program(program,layer,pos))
            if layer==255:
                path=src/"final-head"/f"final-head-pos{pos}.npz"
            else:
                path=src/"layer-vectors"/f"{label}-pos{pos}.npz"
            copy2(path,case/"reference.npz")
            record=h["layers"][layer if layer!=255 else 24]
            info={"layer":layer,"position":pos,"history_tokens":pos,"context_including_current":pos+1,
                  "hidden_bond_offset":16384,"prefix":1,
                  "required_caps":"0x0000083f","active_m":1,
                  "valid_slots":1,"last_commit_prefix":1}
            with np.load(path,allow_pickle=False) as data:
                case.joinpath("bond-input.f32").write_bytes(as_float(data["input" if layer==255 else "layer_input"]))
                if layer==255:
                    scores=data["logits_s32"]
                    token=int(scores.argmax())
                    info.update(top1_token=token,top1_score_raw=int(scores[token]))
                    case.joinpath("logits.s32").write_bytes(np.asarray(scores,dtype="<i4").tobytes())
                    case.joinpath("slot0.gold").write_bytes(struct.pack("<IiII",token,int(scores[token]),0xffffffff,0))
                    case.joinpath("bond-normalized.f32").write_bytes(as_float(data["norm_output"]))
                else:
                    case.joinpath("bond-output.f32").write_bytes(as_float(data["layer_out"]))
                    info.update(top1_token=None,mailbox_note="isolated layer executes no LM_HEAD_TOPK")
                if layer==0:
                    info.update(state_off=record[7],conv_state_off=record[8])
                    case.joinpath("state-active.dn").write_bytes(as_float(data["state_before"]))
                    case.joinpath("state-shadow.dn").write_bytes(as_float(data["state_after"]))
                    case.joinpath("state-active.conv").write_bytes(as_float(data["conv"].T[:-1]))
                    case.joinpath("state-shadow.conv").write_bytes(as_float(data["conv"].T[1:]))
                elif layer==3:
                    info.update(kv_layer_off=record[9],kv_write_off=record[9]+pos*KV_RECORD)
                    current=bytes(data["native_kv_record"])
                    if pos:
                        prior=src/"layer-vectors"/f"{label}-pos0.npz"
                        with np.load(prior,allow_pickle=False) as first:
                            case.joinpath("kv-active.bin").write_bytes(bytes(first["native_kv_record"]))
                    else:
                        case.joinpath("kv-active.bin").write_bytes(b"")
                    case.joinpath("kv-shadow.record").write_bytes(current)
            case.joinpath("scenario.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("model",choices=("0.8B","2B"))
    a=p.parse_args()
    make(a.source,a.dest,a.model)
