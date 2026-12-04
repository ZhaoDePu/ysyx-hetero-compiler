"""The C36 C99 stage runner with an independently computed Wave2 reference HAL."""
import argparse
import ctypes as ct
import hashlib
import json
import mmap
from pathlib import Path
import struct

import numpy as np

from firmware.gen2_npc.build import HEADER as TCM_TEXT, link_text, push
from tools.c26.reference import State
from tools.c30.schedule import transfer
from tools.c31.layer_table import HEADER, LAYER
from tools.c34.capture import LayerCapture
from tools.c33.capture import RangedDense
from tools.c34.execution import compact
from tools.c34.kv import encode
from tools.c35.head import geometry
from tools.c35.history import decode
from tools.c36.pool import Pool, KV, LOW_SIZE, HIGH_SIZE

REF_ONLY=int.from_bytes(b"C36R","little")
W4_ADDRESS=0x800000000


class Memory(ct.Structure):
    _fields_=[("arena",ct.POINTER(ct.c_uint8)),("base",ct.c_uint64),("size",ct.c_uint64),("device_words",ct.c_int)]


class Stage(ct.Structure):
    _fields_=[("meta",ct.c_uint32*23),("npc",ct.c_uint8*16384),("vc",ct.c_uint8*2048),
              ("npc_size",ct.c_size_t),("vc_size",ct.c_size_t),("path",ct.c_char_p)]


Callback=ct.CFUNCTYPE(ct.c_int,ct.c_void_p,ct.POINTER(Memory),ct.POINTER(Stage),ct.POINTER(ct.c_uint64))


def reference_plan(directory,weights,table,obj,steps,prompt_json=None):
    blob=table.read_bytes()
    embed,_,width,_,_=geometry(blob)
    prompt=[]
    if prompt_json is not None:
        prompt=json.loads(prompt_json.read_bytes())["frozen_prompt"]
    if not 1 <= steps <= 512 or len(prompt)>steps:
        raise ValueError("invalid reference step/prompt count")
    ctx=512 if steps>128 else 128
    pool=Pool(weights.stat().st_size,ctx,width*4)
    args=HEADER.unpack_from(blob)
    rows=[LAYER.unpack_from(blob,args[3]+i*16) for i in range(24)]
    directory.mkdir()
    (directory/"C31L.bin").write_bytes(blob)
    (directory/"plan.bin").write_bytes(struct.pack("<10I",REF_ONLY,pool.weights,pool.peak,
           pool.hidden,pool.hidden_bytes,embed,steps|(len(prompt)<<16),248045,pool.constants,pool.scratch))
    if prompt:
        (directory/"prompt.bin").write_bytes(struct.pack(f"<{len(prompt)}I",*prompt))
    # The software HAL performs the operators. Its metadata-only companion
    # supplies representative TMA spans so the same C99 relocator runs.
    text=link_text(obj).ljust(TCM_TEXT,b"\0")
    records=compact(push(0,transfer("software probe read",0,W4_ADDRESS+pool.hidden,0x10000,64).descriptor))
    records+=compact(push(2,transfer("software probe write",2,W4_ADDRESS+pool.scratch,0x10000,64).descriptor))
    start=1088
    image=text+struct.pack("<III",start,start+len(records),0).ljust(64,b"\0")+records
    for pos in range(steps):
        td=directory/f"token{pos:03d}"
        td.mkdir()
        for layer in range(25):
            folder=td/f"{layer:02d}"
            folder.mkdir()
            conv=dn=kv=(0,0,0)
            hidden=pool.scratch if layer<24 else 0
            top=pool.scratch if layer==24 else 0
            if layer<24:
                kind,slot=rows[layer][1],rows[layer][6]
                if kind==0:
                    conv=(pool.scratch+pool.hidden_bytes,pool.conv(1-pos%2,slot),pool.conv_bytes)
                    dn=(conv[0]+conv[2],pool.dn(1-pos%2,slot),pool.dn_bytes)
                else:
                    kv=(pool.scratch+pool.hidden_bytes,pool.kv(slot,pos),KV)
            meta=[layer,pool.constants,0,pool.scratch,2<<20,hidden,*conv,*dn,*kv,top,1,0,1,0,0,0,0]
            for name,value in (("npc",image),("vc",bytes(4)),("static",b""),("meta",struct.pack("<23I",*meta))):
                (folder/f"{name}.bin").write_bytes(value)


def dtype(m,dtype,addr,n):
    mem=ct.addressof(m.arena.contents)
    return np.frombuffer((ct.c_uint8*(n*np.dtype(dtype).itemsize)).from_address(mem+addr),dtype)


def write(m, addr, arr):
    raw=arr if isinstance(arr,bytes) else np.ascontiguousarray(arr).tobytes()
    ct.memmove(ct.addressof(m.arena.contents)+addr,raw,len(raw))


def digest(data):
    return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def run(root, source, weights, native, wave, runtime, out, steps, fail_stage, seed=None, word_io=False, mtp_library=None, mtp_out=None):
    meta=struct.unpack("<10I",(root/"plan.bin").read_bytes())
    _,_,_,_,hidden,_,count,token,_,_=meta
    prompts=count>>16
    prompt=struct.unpack(f"<{prompts}I",(root/"prompt.bin").read_bytes()) if prompts else ()
    if seed is not None:
        if meta[0]!=REF_ONLY:
            raise ValueError("seed override is reserved for reference-only plans")
        with (root/"plan.bin").open("r+b") as f:
            f.seek(28)
            f.write(struct.pack("<I",seed))
        token=seed
    pool=Pool(weights.stat().st_size,512 if (count&65535)>128 else 128,hidden)
    size=LOW_SIZE if hidden==4096 else HIGH_SIZE
    base=0x40000000 if hidden==4096 else 0x800000000
    buf=mmap.mmap(-1,size)
    first=ct.c_uint8.from_buffer(buf)
    mem=Memory(ct.pointer(first),base,size,int(word_io))
    model=LayerCapture(RangedDense(source,weights,native),wave)
    independent=LayerCapture(RangedDense(source,weights,native),wave,capture_layers=tuple(range(24)))
    strict=State()
    history_keys={}
    independent_cache={}
    decoded_trace=[]
    error=[]
    mtp=None
    if mtp_library is not None:
        if mtp_out is None or prompts or steps<3 or fail_stage is not None:
            raise ValueError("MTP replay requires a greedy reference run and an output path")
        from tools.c36.speculation import Replay
        mtp=Replay(independent,mtp_library,steps)

    def step(_, mp, ptr, cycles):
        try:
            stage=ptr.contents
            d=stage.meta
            m=mp.contents
            folder=Path(stage.path.decode())
            i=d[0]
            pos=int(folder.parent.name[5:])
            if i==0 and pos<prompts:
                replay_state["token"]=prompt[pos]
            if fail_stage==i:
                return -1
            x=dtype(m,"<f4",pool.hidden,hidden//4).copy()
            if i==24:
                reference={}
                independent.step(replay_state["token"],strict,capture=reference)
                reference_norm=independent.norm("model.language_model.norm",reference[23]["layer_out"])
                ref_logits=independent.lin("model.language_model.embed_tokens",reference_norm)
                z=model.norm("model.language_model.norm",x)
                logits=model.lin("model.language_model.embed_tokens",z)
                if not (np.array_equal(z.view("<u4"),reference_norm.view("<u4"))
                        and np.array_equal(logits.view("<u4"),ref_logits.view("<u4"))):
                    raise ValueError("Wave2 reference-stage head differs from independent full token")
                for key,ref in strict.linear.items():
                    conv,dn=history_keys[key]
                    if (digest(ref[0].T),digest(ref[1])) != (conv,dn):
                        raise ValueError("persistent linear state differs")
                for layer,kind in enumerate(independent.c["layer_types"]):
                    if kind!="full_attention":
                        continue
                    key=f"model.language_model.layers.{layer}.self_attn."
                    ref=reference[layer]
                    v=ref["weight:"+key+"v_proj"].reshape(2,256)
                    packed,_=encode(np.concatenate((ref["rope_k"],v)))
                    independent_cache[key]=independent_cache.get(key,b"")+packed
                    if hashlib.sha256(independent_cache[key]).hexdigest()!=history_keys[key]:
                        raise ValueError("persistent native KV8 state differs")
                if prompts and 0<=pos-prompts+1<64:
                    logits=logits.copy()
                    logits[[248044,248046]]=-np.inf
                j=int(np.argmax(logits))
                write(m,d[15],struct.pack("<fI",float(logits[j]),j))
                decoded_trace.append(dict(position=pos,seed=replay_state["token"],token=j,
                                         hidden_sha256=digest(z),logits_sha256=digest(logits)))
                if mtp is not None:
                    mtp.observe(pos,replay_state["token"],j,z,strict)
                replay_state["token"]=j
            else:
                kind=model.c["layer_types"][i]
                prefix=f"model.language_model.layers.{i}."
                state=State()
                state.pos=pos
                if kind=="linear_attention":
                    k=prefix+"linear_attn."
                    slot=(d[10]-pool.dn((pos+1)&1,0))//(pool.dn_bytes+pool.conv_bytes)
                    assert 0<=slot<18
                    if pos:
                        conv=dtype(m,"<f4",pool.conv(pos&1,slot),pool.conv_bytes//4).reshape(3,-1).T.copy()
                        dn=dtype(m,"<f4",pool.dn(pos&1,slot),pool.dn_bytes//4).reshape(16,128,128).copy()
                        state.linear[k]=(conv,dn)
                else:
                    k=prefix+"self_attn."
                    slot=(d[13]-pool.kv(0,pos))//(pool.context*KV)
                    assert 0<=slot<6
                    if pos:
                        prev=dtype(m,"u1",pool.kv(slot,0),pos*KV).tobytes()
                        state.kv[k]=[tuple(t.reshape(2,2,256)) for t in decode(prev)]
                cap={}
                out=model.layer(prefix,x,state,kind,cap)
                if kind=="linear_attention":
                    conv,dn=state.linear[k]
                    write(m,d[6],conv.T)
                    write(m,d[9],dn)
                    history_keys[k]=(digest(conv.T),digest(dn))
                else:
                    vals=cap["weight:"+prefix+"self_attn.v_proj"].reshape(2,256)
                    packed,_=encode(np.concatenate((cap["rope_k"],vals)))
                    write(m,d[12],packed)
                    combined=(prev if pos else b"")+packed
                    history_keys[k]=hashlib.sha256(combined).hexdigest()
                write(m,d[5],out)
            cycles[0]=0
            return 0
        except Exception as exc:
            error.append(repr(exc))
            return -1

    replay_state={"token":token}
    lib=ct.CDLL(str(runtime))
    f=lib.c36_run
    f.argtypes=[ct.c_char_p,ct.c_char_p,ct.POINTER(Memory),ct.c_uint32,ct.c_uint,
                Callback,ct.c_void_p]
    f.restype=ct.c_int
    result=f(bytes(root),bytes(weights),ct.byref(mem),0,steps,Callback(step),None)
    if fail_stage is not None:
        if result!=-3 or error or decoded_trace or any(dtype(mem,"u1",pool.dn(0,0),18*(pool.dn_bytes+pool.conv_bytes))):
            raise ValueError("failed stage changed the committed state")
        out.write_text(json.dumps({"commit":False,"committed_dn_and_conv_unchanged":True})+"\n")
    else:
        if result or error or len(decoded_trace)!=steps:
            raise ValueError(f"software runtime failed: {result} {error}")
        if mtp is not None:
            mtp_out.write_text(json.dumps(mtp.finish(),indent=2)+"\n")
        out.write_text(json.dumps(decoded_trace,indent=2)+"\n")


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    a=sub.add_parser("plan")
    for n in ("directory","weights","table","obj"):
        a.add_argument(n,type=Path)
    a.add_argument("--steps",type=int,default=8)
    a.add_argument("--prompt-json",type=Path)
    b=sub.add_parser("run")
    for n in ("root","source","weights","native","wave","runtime","out"):
        b.add_argument(n,type=Path)
    b.add_argument("--steps",type=int,default=8)
    b.add_argument("--fail-stage",type=int)
    b.add_argument("--seed",type=int)
    b.add_argument("--word-io",action="store_true")
    b.add_argument("--mtp-library",type=Path)
    b.add_argument("--mtp-out",type=Path)
    args=vars(p.parse_args())
    (reference_plan if args.pop("action")=="plan" else run)(**args)

if __name__=="__main__":
    cli()
