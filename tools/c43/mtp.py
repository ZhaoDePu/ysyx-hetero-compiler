"""Drive the C99 host runtime with real Qwen Wave2 weights and recorded native drafts."""
import argparse
import ctypes as C
import json
from pathlib import Path

from tools.c26.evaluate import pick, prefill
from tools.c28.decode_gold import state_bytes
from tools.c32.eval import EOS
from tools.c32.model import AuditedDense, Wave2
from tools.c36.speculation import fork
from tools.c42.bench import greedy

U16=C.c_uint16
U32=C.c_uint32
U8=C.c_uint8
P=C.c_void_p


class Program(C.Structure):
    _fields_=[("bytes",P),("size",C.c_size_t),("commands",U32),("m",U32),("flags",U32)]


class Session(C.Structure):
    _fields_=[("caps",U32),("context_tokens",U32),("next_token",U32),("visible_bank",C.c_uint),
              ("last_epoch",U16),("have_epoch",C.c_int),("poisoned",C.c_int)]


class Reply(C.Structure):
    _fields_=[("epoch",U16),("prefix",U8),("writes_drained",U8),("fault",U8),("token",U32*4)]


Start=C.CFUNCTYPE(C.c_int,P,P,C.c_size_t,C.POINTER(U32),C.c_uint,C.c_uint,C.POINTER(U16))
Finish=C.CFUNCTYPE(C.c_int,P,C.POINTER(Reply))
Cancel=C.CFUNCTYPE(C.c_int,P)


class Transport(C.Structure):
    _fields_=[("context",P),("start",Start),("finish",Finish),("cancel",Cancel)]


def test_k(model, lib, prompt, image, k):
    state, _, _, scores=prefill(model,prompt["prompt_ids"],False)
    baseline,snapshots=greedy(model,state,scores,25)
    box={"epoch":0,"trial":None,"error":None}
    p=Program()
    s=Session()
    raw=C.create_string_buffer(image,len(image))
    assert not lib.g3_parse(C.byref(p),raw,len(image),4095)
    assert not lib.g3_open(C.byref(s),0x5a313547,0x30001,4095,baseline[0])
    s.context_tokens=state.pos

    @Start
    def start(_opaque,data,n,tokens,m,shadow,epoch):
        try:
            if m!=k+1 or shadow==s.visible_bank or n!=len(image):
                raise ValueError("host passed wrong trial metadata")
            box["epoch"]+=1
            epoch[0]=box["epoch"]
            wire=C.string_at(data,n)
            count=int.from_bytes(wire[8:12],"little")
            prefix=wire[64+32*(count-1)+7]>>4
            rt=fork(state)
            box["reply"]=Reply()
            reply=box["reply"]
            reply.epoch=epoch[0]
            reply.prefix=prefix
            reply.writes_drained=1
            for i in range(m):
                _,logits=model.step(tokens[i],rt)
                reply.token[i]=pick(logits,EOS,False)
                if prefix==i+1:
                    box["trial"]=fork(rt)
            return 0
        except Exception as exc:
            box["error"]=repr(exc)
            return -1

    @Finish
    def finish(_opaque,ptr):
        ptr[0]=box["reply"]
        return 0

    @Cancel
    def cancel(_opaque):
        box["trial"]=None
        return 0

    transport=Transport(None,start,finish,cancel)
    tried=prompt["mtp"][k-1]["proposed_ids"][:4]
    consumed=0
    prefixes=[]
    for row in tried:
        if s.next_token!=row[0]:
            raise ValueError("frozen draft input drift")
        draft=(U32*k)(*row[1:])
        out=(U32*4)()
        delivery=C.c_uint()
        box["trial"]=None
        if lib.g3_decode(C.byref(s),C.byref(p),C.byref(transport),draft,k,out,C.byref(delivery)):
            raise ValueError(f"C99 MTP control failed: {box['error']}")
        count=delivery.value
        if box["trial"] is None or list(out)[:count]!=baseline[consumed+1:consumed+count+1]:
            raise ValueError("MTP commit token drift")
        consumed+=count
        state=box["trial"]
        if state_bytes(state)!=snapshots[consumed-1]:
            raise ValueError("MTP committed state drift")
        prefixes.append(count)
    return dict(k=k,rounds=len(tried),token_exact=consumed,committed_state_exact=True,
                prefixes=prefixes,starts=box["epoch"])


def main():
    a=argparse.ArgumentParser(description=__doc__)
    for arg in ("source","weights","native","wave","interop","draft","host","out"):
        a.add_argument(arg,type=Path)
    p=a.parse_args()
    lib=C.CDLL(str(p.host))
    lib.g3_open.argtypes=[C.POINTER(Session),U32,U32,U32,U32]
    lib.g3_parse.argtypes=[C.POINTER(Program),P,C.c_size_t,U32]
    lib.g3_decode.argtypes=[C.POINTER(Session),C.POINTER(Program),C.POINTER(Transport),
                            C.POINTER(U32),C.c_uint,C.POINTER(U32),C.POINTER(C.c_uint)]
    model=Wave2(AuditedDense(p.source,p.weights,p.native),p.wave)
    prompt=json.loads(p.draft.read_bytes())["prompts"]["code"]
    result=[]
    for k in (1,2,3):
        out=test_k(model,lib,prompt,(p.interop/f"dual-m{k+1}.g3mc.bin").read_bytes(),k)
        result.append(out)
        print(json.dumps(out),flush=True)
    p.out.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
