"""Run the C99 v3.2 Host against a register-level Wave2 arithmetic backend."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import struct

import numpy as np

from tools.c26.evaluate import pick, prefill
from tools.c26.reference import PREFIX, State
from tools.c28.decode_gold import state_bytes
from tools.c32.eval import EOS
from tools.c32.model import AuditedDense, Wave2
from tools.c34.capture import LayerCapture
from tools.c34.kv import encode
from tools.c35.history import decode
from tools.c36.speculation import fork
from tools.c42.bench import greedy
from tools.c42.replay import WImage
from tools.c43.abi import unpack_program
from tools.c43.mtp import Program
from tools.c44.aux_dir import AUX_HEAD, ENTRY

P=ct.c_void_p
U=ct.c_uint32
Read=ct.CFUNCTYPE(U,P,ct.c_uint)
Write=ct.CFUNCTYPE(None,P,ct.c_uint,U)
Pause=ct.CFUNCTYPE(None,P)
Stage=ct.CFUNCTYPE(ct.c_int,P,ct.POINTER(U),ct.c_uint,ct.c_uint,ct.c_uint)


class IO(ct.Structure):
    _fields_=[("opaque",P),("read",Read),("write",Write),("pause",Pause),("stage",Stage)]


class Span(ct.Structure):
    _fields_=[("addr",ct.c_uint64),("size",ct.c_uint64)]


class Board(ct.Structure):
    _fields_=[("io",IO),("regions",Span*8)]+[(x,U) for x in
              ("caps","timeout","poll","position","max_ctx","hidden","kv_layers","next")]+[
              ("epoch",ct.c_uint16),("bank",ct.c_uint),("poisoned",ct.c_int)]


class Slot(ct.Structure):
    _fields_=[(x,U) for x in ("token","score","fp16","flags")]


class Mail(ct.Structure):
    _fields_=[("header",U),("cycles",ct.c_uint64),("slot",Slot*4),("ids",U*16),
              ("scores",U*16),("counters",(U*4)*6)]


def load_library(path):
    lib=ct.CDLL(str(path))
    lib.g44_open.argtypes=[ct.POINTER(Board),ct.POINTER(IO),ct.POINTER(Span),U,U,U,U,U]
    lib.g44_parse.argtypes=[ct.POINTER(Program),P,ct.c_size_t,U]
    lib.g44_case.argtypes=[ct.POINTER(Board),ct.POINTER(Program),ct.POINTER(U),U,U,ct.POINTER(Mail)]
    lib.g44_step.argtypes=[ct.POINTER(Board),ct.POINTER(Program),ct.POINTER(U),U,
                          ct.POINTER(U),ct.POINTER(U),ct.POINTER(Mail)]
    return lib


class MMIO:
    def __init__(self, lib, hidden, token, pos, evaluate, commit, *, max_ctx=128, base_hi=4, regions=None):
        self.regs={0:0x5a313547,4:0x30002,8:0xfff,0x14:33}
        self.tcm=bytearray(16384)
        self.starts=self.swaps=0
        self.inputs=None
        self.errors=[]
        self.pending=None
        self.proposed=None
        self.evaluate=evaluate
        self.commit=commit
        self.pos=pos
        self.io=IO(None,Read(self.read),Write(self.write),Pause(self.tick),Stage(self.stage))
        self.dev=Board()
        kv_size = (6*max_ctx*1088+4095)//4096*4096
        sizes=[0x10000000,0x2000000,0x400000,0x1400000,0x1400000,kv_size,kv_size,0]
        if regions is None:
            regions=[((base_hi<<32)+i*0x10000000,n) if n else (0,0) for i,n in enumerate(sizes)]
        self.regions=regions
        spans=(Span*8)(*(Span(*row) for row in regions))
        if lib.g44_open(ct.byref(self.dev),ct.byref(self.io),spans,hidden,max_ctx,50000000,32,token):
            raise ValueError("model attach")
        self.dev.position=pos

    def read(self,_ctx,off):
        return self.regs.get(off,0)

    def stage(self,_ctx,tokens,m,pos,bank):
        if pos!=self.pos:
            return -1
        self.inputs=list(tokens[:m])
        self.stage_bank=bank
        return 0

    def write(self,_ctx,off,val):
        if 0x4000<=off<0x8000:
            struct.pack_into("<I",self.tcm,off-0x4000,val)
            return
        if off!=0x10:
            self.regs[off]=val
            return
        if val==2:
            self.regs.update({0x14:0x31,0x100:0,0x18:0})
            self.pending=self.proposed=None
            return
        if val==8:
            self.regs[0x28]^=15
            self.pos+=self.regs[0x1c]>>16&15
            self.commit(self.proposed)
            self.swaps+=1
            return
        try:
            ctl=self.regs[0x1c]
            count,mt=struct.unpack_from("<II",self.tcm,8)
            table_at=struct.unpack_from("<I",self.tcm,20)[0]
            image=bytearray(self.tcm[:table_at+mt*16])
            if image[4]==2: image[4]=1  # The two header versions share the layout.
            head,commands,_=unpack_program(image)
            epoch,m,prefix=ctl&255,ctl>>20&15,ctl>>16&15
            if (m!=len(self.inputs) or count!=len(commands) or m!=head["active_m"]
                or commands[-1].prefix!=(prefix if m==1 or self.tcm[4]==1 else 0) or ctl>>24&15!=(1<<m)-1
                or self.regs[0x20]!=self.pos or self.regs[0x24]!=self.pos
                or (prefix==0)!=(self.stage_bank==2)):
                raise ValueError("MMIO/program mismatch")
            bank=self.stage_bank if prefix else self.dev.bank
            ordering=(0,1,2,3+bank,4-bank,5+bank,6-bank,7)
            for i,j in enumerate(ordering):
                addr=self.regs[0x40+i*8]|self.regs[0x44+i*8]<<32
                if addr!=self.regions[j][0]:
                    raise ValueError("incorrect DDR base binding")
            if any(d.k!=self.pos+1 for d in commands if d.opcode==4):
                raise ValueError("dynamic logical GQA context")
            scores,self.proposed=self.evaluate(commands,self.inputs,prefix)
            head_present=any(d.opcode==5 for d in commands)
            self.regs[0x14]=2|(epoch<<8)
            self.regs[0x100]=0
            self.pending=epoch,prefix,m,head_present,scores
            self.starts+=1
        except Exception as exc:
            self.errors.append(repr(exc))
            self.regs.update({0x14:9,0x18:6})

    def tick(self,_ctx):
        if not self.pending:
            return
        epoch,prefix,m,head,scores=self.pending
        self.pending=None
        self.regs[0x14]=1|4|32|(epoch<<8)|(prefix<<16)
        if head:
            self.regs[0x100]=0x80000000|(epoch<<8)|(prefix<<16)|((1<<m)-1)
            for i,(token,score) in enumerate(scores):
                self.regs[0x110+i*16]=int(token)
                self.regs[0x114+i*16]=int(score)&0xffffffff


def program(lib,path):
    data=path.read_bytes()
    raw=ct.create_string_buffer(data,len(data))
    p=Program()
    if lib.g44_parse(ct.byref(p),raw,len(data),0xfff):
        raise ValueError("g44_parse")
    return p,raw


def raw_f32(path,shape):
    return np.frombuffer(path.read_bytes(),"<f4").copy().reshape(shape)


def verify_layers(lib,model,folder):
    hidden=model.c["hidden_size"]
    aux=(folder/f"aux-{folder.name}.bin").read_bytes()
    results=[]
    for c in sorted(folder.glob("*-pos*")):
        spec=json.loads((c/"scenario.json").read_bytes())
        layer,pos=spec["layer"],spec["position"]
        row=ENTRY.unpack_from(aux,64*(25 if layer==255 else layer+1))
        if AUX_HEAD.unpack_from(aux)[3]!=hidden:
            raise ValueError("incorrect aux head geometry")
        inp=raw_f32(c/"bond-input.f32",(hidden,))

        def exact_aux(offset,reference):
            if reference.tobytes()!=aux[offset:offset+reference.nbytes]:
                raise ValueError(f"aux payload differs at offset {offset}")

        def evaluate(commands,tokens,prefix):
            if prefix!=1 or any(d.layer!=layer for d in commands[:-1]):
                raise ValueError("requested layer mismatch")
            state=State()
            state.pos=pos
            if layer==255:
                with np.load(c/"reference.npz",allow_pickle=False) as reference:
                    exact_aux(row[1],reference["gamma"])
                norm=model.norm(PREFIX+"norm",inp)
                raw=model.w.tc(PREFIX+"embed_tokens.weight",norm)[0]
                if (norm.tobytes()!=(c/"bond-normalized.f32").read_bytes()
                    or raw.tobytes()!=(c/"logits.s32").read_bytes()):
                    raise ValueError("actual final norm or head changed")
                token=int(raw.argmax())
                return [(token,int(raw[token]))],None
            base=f"{PREFIX}layers.{layer}."
            if layer==0:
                state.linear[base+"linear_attn."]=(
                    raw_f32(c/"state-active.conv",(3,6144)).T.copy(),
                    raw_f32(c/"state-active.dn",(16,128,128)))
            if layer==3 and pos:
                cache=decode((c/"kv-active.bin").read_bytes()).reshape(pos,2,2,256)
                state.kv[base+"self_attn."]=[(record[0].copy(),record[1].copy()) for record in cache]
            trace={}
            result=model.layer(base,inp,state,model.c["layer_types"][layer],trace)
            with np.load(c/"reference.npz",allow_pickle=False) as reference:
                exact_aux(row[1],reference["input_gamma"])
                exact_aux(row[2],reference["post_attn_gamma"])
                if layer==0:
                    exact_aux(row[3],reference["conv_weight"])
                    log_a=np.frombuffer(aux,"<f4",16,row[4])
                    if (-np.exp(log_a)).tobytes()!=reference["neg_a"].tobytes():
                        raise ValueError("derived negative exponent scale differs")
                    exact_aux(row[5],reference["gate_bias"])
                    exact_aux(row[6],reference["dn_gamma"])
                else:
                    exact_aux(row[3],reference["q_gamma"])
                    exact_aux(row[4],reference["k_gamma"])
            if result.tobytes()!=(c/"bond-output.f32").read_bytes():
                raise ValueError("hidden differs")
            if layer==0:
                history,rows=state.linear[base+"linear_attn."]
                if (rows.tobytes()!=(c/"state-shadow.dn").read_bytes()
                    or history.T.astype("<f4").tobytes()!=(c/"state-shadow.conv").read_bytes()):
                    raise ValueError("state shadow differs")
            if layer==3:
                key=trace["rope_k"]
                value=trace["weight:"+base+"self_attn.v_proj"].reshape(2,256)
                packed,_=encode(np.concatenate((key,value)))
                if packed!=(c/"kv-shadow.record").read_bytes():
                    raise ValueError("GQA KV8 shadow differs")
            return [],None

        mm=MMIO(lib,hidden,0,pos,evaluate,lambda x:None)
        p,raw=program(lib,c/"case.g3mc.bin")
        reply=Mail()
        token=(U*1)(0)
        if lib.g44_case(ct.byref(mm.dev),ct.byref(p),token,1,int(layer==255),ct.byref(reply)):
            raise ValueError(f"{c.name}: {mm.errors}")
        if layer==255 and (reply.slot[0].token!=spec["top1_token"] or
                           ct.c_int32(reply.slot[0].score).value!=spec["top1_score_raw"]):
            raise ValueError("final mailbox differs")
        print(json.dumps({"case":c.name,"starts":mm.starts,"byte_diff":0}),flush=True)
        results.append(c.name)
    return results


def verify_mtp(lib,model,folder,trace):
    prompt=json.loads(trace.read_bytes())["prompts"]["code"]
    saved,_,_,scores=prefill(model,prompt["prompt_ids"],False)
    baseline,snapshots=greedy(model,saved,scores,25)
    result=[]
    for k in (1,2,3):
        active=fork(saved)

        def evaluate(commands,tokens,prefix):
            if {d.layer for d in commands}!=set(range(24))|{255}:
                raise ValueError("full-model subgraph coverage")
            state=fork(active)
            values=[]
            confirm=None
            for i,token in enumerate(tokens):
                _,logits=model.step(token,state)
                values.append((pick(logits,EOS,False),0))
                if prefix==i+1:
                    confirm=fork(state)
            return values,confirm

        def commit(state):
            nonlocal active
            if state is None:
                raise ValueError("trial attempted durable publication")
            active=state

        mm=MMIO(lib,model.c["hidden_size"],baseline[0],active.pos,evaluate,commit)
        p,raw=program(lib,folder/f"dual-m{k+1}.g3mc.bin")
        consumed=0
        prefixes=[]
        for proposed in prompt["mtp"][k-1]["proposed_ids"][:4]:
            m=Mail()
            draft=(U*k)(*proposed[1:])
            out=(U*4)()
            count=U()
            if (mm.dev.next!=proposed[0] or
                lib.g44_step(ct.byref(mm.dev),ct.byref(p),draft,k,out,ct.byref(count),ct.byref(m))):
                raise ValueError(f"v3.2 MTP transaction: {mm.errors}")
            if list(out)[:count.value]!=baseline[consumed+1:consumed+count.value+1]:
                raise ValueError("confirmed tokens drifted")
            consumed+=count.value
            if state_bytes(active)!=snapshots[consumed-1]:
                raise ValueError("durable hashes drifted")
            prefixes.append(count.value)
        entry={"k":k,"rounds":4,"tokens":consumed,"prefixes":prefixes,"starts":mm.starts,"swaps":mm.swaps}
        result.append(entry)
        print(json.dumps(entry),flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for f in ("source","weights","native","wave","wimage","golden","interop","draft","host","output"):
        p.add_argument(f,type=Path)
    p.add_argument("--layers-only",action="store_true")
    p.add_argument("--mtp-only",action="store_true")
    a=p.parse_args()
    lib=load_library(a.host)
    outcome={}
    if not a.mtp_only:
        w=WImage(a.source,a.weights,a.native,a.wimage,a.golden)
        outcome["layers"]=verify_layers(lib,LayerCapture(w,a.wave),a.interop)
    if not a.layers_only:
        model=Wave2(AuditedDense(a.source,a.weights,a.native),a.wave)
        outcome["mtp"]=verify_mtp(lib,model,a.interop,a.draft)
    a.output.write_text(json.dumps(outcome,indent=2)+"\n")
