"""Emit C48B review images from the verified C48A body and its 16K shortlist."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import shutil
import struct

import numpy as np

from tools.c43.abi import Descriptor, HEADER, NULL, NO_AUX, SRAM, WIRE
from tools.c44.aux_dir import AUX_HEAD, AUX_MAGIC, ENTRY, PAYLOAD_START
from tools.c48a.rtl_layer import compile_layer

CTX = (128, 512, 1024, 2048)
WIDTH = 16384
TAP = 0x18000 // 64
CAPACITY = 0x3280


def split(image):
    header = list(HEADER.unpack_from(image))
    count, desc, table = header[1], header[3], header[4]
    commands = [Descriptor.read(WIRE.unpack_from(image, desc + i * 32)) for i in range(count)]
    return header, commands, image[table:]


def encode(header, commands, tensors):
    header[1] = len(commands)
    header[4] = 64 + 32 * len(commands)
    linked = []
    for i, cmd in enumerate(commands):
        previous = 1 << linked[-1].prod if linked else 0
        linked.append(replace(cmd, prod=i % 16 if cmd.opcode != 6 else 0, waits=previous))
    out = HEADER.pack(*header) + b"".join(WIRE.pack(*x.words()) for x in linked) + tensors
    if len(out) > CAPACITY or linked[-1].opcode != 6:
        raise ValueError("monitor window or BARRIER")
    return out


def main_image(image):
    hdr, commands, tensors = split(image)
    if hdr[7] not in (1, 2, 3, 4) or commands[-1].opcode != 6:
        raise ValueError("target mode")
    final, = [x for x in commands if (x.opcode,x.subop,x.layer,x.aux)==(3,1,255,24)]
    # The candidate VOP writes FP32 to fixed block 1536, within the A8 role.
    # Run only after the full head (the last A8 reader), while hidden is live.
    tap = replace(final, subop=6, epi=0, src1=0, dst=TAP)
    return encode(hdr, commands[:-1] + [tap, commands[-1]], tensors)


def draft_image(meta, w4, metadata, *, repair):
    hdr, commands, tensors = split(compile_layer(meta, WIDTH, w4, metadata, True))
    h = meta["heads"][str(WIDTH)]["k"]
    embed = SRAM["residual"][0]//64
    if SRAM["a8"][0]//64 + 2*(h//64)+(h//1024) > TAP:
        raise ValueError("PREP panel overlaps the tapped hidden state")
    prep = Descriptor(3,5,255,0,1,0,0,0,0,h,2*h,NULL,NULL,embed,TAP,
                      SRAM["a8"][0]//64,24)
    if repair:
        # Signed RTL supports normal GQA, including native KV8 write. Its
        # projection and attention outputs are dead after the final barrier.
        end = replace(commands[-1], src0=0, aux=NO_AUX)
        commands = [*commands[:7],end]
    return encode(hdr, [prep, *commands], tensors)


def directory(pack, meta, config, ctx):
    h = config["hidden_size"]
    f = config["intermediate_size"]
    b = bytearray(AUX_HEAD.pack(AUX_MAGIC,24,64,h,f,8,2,256,16,64,ctx,
                                config["rms_norm_eps"],config["rope_parameters"]["rope_theta"],0,0))
    b.extend(bytes(PAYLOAD_START-len(b)))
    raw = (pack/"body.aux").read_bytes()

    def put(name, length):
        info = meta["body"][name+".weight"]
        i = len(b)
        data = raw[info["offset"]:info["offset"]+info["bytes"]]
        if len(data) != length or i % 64:
            raise ValueError(name)
        b.extend((np.frombuffer(data,dtype="<f4")+np.float32(1)).astype("<f4").tobytes())
        return i

    p = "mtp.layers.0."
    entry = [1,put(p+"input_layernorm",4*h),put(p+"post_attention_layernorm",4*h),
             put(p+"self_attn.q_norm",1024),put(p+"self_attn.k_norm",1024),
             NULL,NULL,NULL,NULL,0,1024,4*h,0,0,0,0]
    ENTRY.pack_into(b,64,*entry)
    final = [2,put("mtp.norm",4*h),NULL,put("mtp.pre_fc_norm_embedding",4*h),
             put("mtp.pre_fc_norm_hidden",4*h),*([NULL]*5),0,4*h,0,0,0,0]
    ENTRY.pack_into(b,64+24*64,*final)
    return b


def build(pack, config, target, out):
    out.mkdir(parents=True, exist_ok=False)
    meta = json.loads((pack/"image.json").read_text())
    config = json.loads(config.read_text())["text_config"]
    w4, metadata = ((pack/("body."+key)).stat().st_size for key in ("w4","meta"))
    outputs = {}
    for key in ("w4","meta"):
        dest = out/("draft."+key)
        with dest.open("wb") as f:
            for source in (pack/("body."+key), pack/str(WIDTH)/("head."+key)):
                with source.open("rb") as src:
                    shutil.copyfileobj(src, f)
    ids = (pack/str(WIDTH)/"global-id.u32").read_bytes()
    tokens = np.frombuffer(ids,dtype="<u4")
    if len(tokens)!=WIDTH or tokens[-1]>=248320 or np.any(tokens[1:]<=tokens[:-1]):
        raise ValueError("invalid shortlist")
    (out/"global-id.u32").write_bytes(ids)
    for ctx in CTX:
        (out/f"draft-ctx{ctx}.aux").write_bytes(directory(pack,meta,config,ctx))
    for phase in ("draft","repair"):
        (out/f"{phase}.g3mc.bin").write_bytes(draft_image(meta,w4,metadata,repair=phase=="repair"))
    for source in sorted(target.glob("*.g3mc.bin")):
        head = HEADER.unpack_from(source.read_bytes())
        if head[7] not in (1,2,3,4) or head[6]&2:
            continue
        (out/("tap-"+source.name)).write_bytes(main_image(source.read_bytes()))
    if not any(out.glob("tap-*.g3mc.bin")):
        raise ValueError("missing target images")
    for path in sorted(out.iterdir()):
        outputs[path.name] = {"bytes":path.stat().st_size,
                              "sha256":sha256(path.read_bytes()).hexdigest()}
    return outputs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("pack","config","target","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    a = p.parse_args()
    paths = build(a.pack,a.config,a.target,a.out)
    (a.out/"programs.json").write_text(json.dumps(paths,indent=2)+"\n")
