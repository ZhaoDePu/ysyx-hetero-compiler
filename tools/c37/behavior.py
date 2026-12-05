"""Run the actual NPC image with an architectural Wave2 layer-body model.

The C99 RV32E interpreter dispatches every descriptor and checks the engine
footprints and mailbox protocol. A completed layer is refined to the Wave2-C99
layer function. This backend does not emulate individual VC micro-operations.
"""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from tools.c26.reference import State
from tools.c28.decode_gold import state_bytes
from tools.c30.cpu import safe_fib
from tools.c32.eval import decode, EOS
from tools.c33.capture import RangedDense
from tools.c34.capture import LayerCapture
from tools.c36.speculation import Replay

CALLBACK = ct.CFUNCTYPE(ct.c_int,ct.c_void_p,ct.c_uint32,ct.POINTER(ct.c_uint32))


def as_bits(a):
    return np.ascontiguousarray(a,dtype="<f4").view("<u4")


def digest(a):
    return hashlib.sha256(as_bits(a).tobytes()).hexdigest()


def fib_test(text):
    """A position-limited generation may end after the complete function."""
    try:
        return safe_fib(text), "complete response"
    except SyntaxError:
        # Frame truncation can remove the final markdown fence while retaining
        # a complete, dedented Python function. Do not rewrite the generated text.
        lines=text.splitlines()
        start=next(i for i,line in enumerate(lines) if line.startswith("def fib("))
        stop=next((i for i in range(start+1,len(lines)) if lines[i] and not lines[i][0].isspace()),None)
        if stop is None:
            raise ValueError("generation ended inside the Python function")
        return safe_fib("\n".join(lines[start:stop])), "complete function before context cutoff"


def run(args):
    case=json.loads((args.image/"case.json").read_bytes())
    layout=json.loads((args.image/"tcm.json").read_bytes())
    if not case.get("context_ready") or args.steps>128:
        raise ValueError("behavioral replay requires the context-enabled image and at most 128 positions")
    image=bytearray((args.image/"npc.bin").read_bytes())
    start=layout["param_offset"]
    base,hi=struct.unpack_from("<II",image,start+32)
    base|=hi<<32
    width=(args.image/"input.bin").stat().st_size
    span=0x20000000 if width==4096 else 0x60000000
    caps=0x3ef if width==4096 else 0x3ff
    candidate_wave=getattr(args,"candidate_wave",None)
    experimental=candidate_wave is not None
    model=LayerCapture(RangedDense(args.source,args.weights,args.native),candidate_wave or args.wave)
    oracle=LayerCapture(RangedDense(args.source,args.weights,args.native),args.wave,
                        capture_layers=tuple(range(24)))
    active=State()
    strict=State()
    prompt=json.loads(args.prompt.read_bytes())["frozen_prompt"] if args.prompt else []
    mtp=Replay(model if experimental else oracle,args.mtp,args.steps) if args.mtp else None
    if len(prompt)>args.steps or (prompt and mtp):
        raise ValueError("invalid prompt length or MTP/prompt combination")
    execute=ct.CDLL(str(args.isa)).c37_execute
    execute.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_uint64,ct.c_uint64,ct.c_uint32,
                      CALLBACK,ct.c_void_p,ct.POINTER(ct.c_uint64)]
    execute.restype=ct.c_int
    token=case["seed"]
    trace=[]
    baseline_token=token
    for pos in range(args.steps):
        token=prompt[pos] if pos<len(prompt) else token
        expected={}
        baseline_token=prompt[pos] if pos<len(prompt) else baseline_token
        oracle.step(baseline_token,strict,capture=expected)
        last=expected[23]["layer_out"]
        gold=oracle.norm("model.language_model.norm",last)
        logits=oracle.lin("model.language_model.embed_tokens",gold)
        if prompt and 0<=pos-len(prompt)+1<64:
            logits=logits.copy()
            logits[list(EOS)]=-np.inf
        expected_token=int(np.argmax(logits))
        retained=[]
        errors=[]
        current=model.w.embed(token)
        predicted=None
        comparison=None
        actual_logits=None
        actual_norm=None

        def layer(_,i,mail):
            nonlocal current,predicted,comparison,actual_logits,actual_norm
            try:
                if i<24:
                    current=model.layer(f"model.language_model.layers.{i}.",current,active,model.c["layer_types"][i])
                    if not experimental and not np.array_equal(as_bits(current),as_bits(expected[i]["layer_out"])):
                        raise ValueError(f"L{i} differed")
                    retained.append(digest(current))
                else:
                    normalized=model.norm("model.language_model.norm",current)
                    candidate=model.lin("model.language_model.embed_tokens",normalized)
                    if prompt and 0<=pos-len(prompt)+1<64:
                        candidate=candidate.copy()
                        candidate[list(EOS)]=-np.inf
                    predicted=int(np.argmax(candidate))
                    if not experimental and (predicted!=expected_token or not np.array_equal(as_bits(candidate),as_bits(logits))):
                        raise ValueError("logits/greedy token differs")
                    if experimental:
                        from tools.c40.precision import compare_logits
                        comparison=compare_logits(logits,candidate)
                        actual_logits,actual_norm=candidate,normalized
                    mail[0]=predicted
                return 0
            except Exception as exc:
                errors.append(repr(exc))
                return -1

        struct.pack_into("<II",image,start+64,pos&1,pos)
        if case.get("cached_history"):
            struct.pack_into("<I",image,start+84,max(pos-1,0))
        buf=(ct.c_uint8*len(image)).from_buffer(image)
        n=ct.c_uint64()
        if execute(buf,len(image),base,span,caps,CALLBACK(layer),None,ct.byref(n)):
            raise ValueError(f"linked image failed at position {pos}, after {n.value} RV instructions: {errors}")
        active.pos+=1
        committed=state_bytes(active)
        if len(retained)!=24 or (not experimental and (predicted!=expected_token or committed!=state_bytes(strict))):
            raise ValueError(f"incorrect committed state at position {pos}")
        if mtp is not None:
            mtp.observe(pos,token,predicted,actual_norm if experimental else gold,active if experimental else strict)
        result=dict(position=pos,input=token,token=predicted,hidden_sha256=digest(gold),
                    logits_sha256=digest(logits),layers=retained,state=committed,starts=1,instructions=n.value)
        if experimental:
            result.update(hidden_sha256=digest(actual_norm),logits_sha256=digest(actual_logits),
                          baseline_input=baseline_token,baseline_token=expected_token,
                          state_exact=committed==state_bytes(strict),logit_error=comparison)
        trace.append(result)
        qualifier=(f"ordered token {expected_token}, cosine {comparison['cosine']:.12f}"
                   if experimental else "24 layers/state exact")
        print(f"position {pos}: {token} -> {predicted}, RV32E {n.value:,} instructions, {qualifier}",flush=True)
        token=predicted
        baseline_token=expected_token
    raw=dict(model=case["source"],scope=("RV32E transport with striped Wave2-C99 arithmetic vs ordered FP32"
             if experimental else "RV32E binary executed with Wave2-C99 layer-body semantics"),steps=trace)
    if mtp is not None: raw["mtp"]=mtp.finish()
    if prompt:
        generated=[r["token"] for r in trace[len(prompt)-1:]]
        text=decode(args.source,generated)
        raw["generated_text"]=text
        try:
            raw["fib_tests"],raw["fib_scope"]=fib_test(text)
        except (ValueError,SyntaxError,StopIteration) as exc:
            raw["fib_error"]=str(exc)
    args.out.write_text(json.dumps(raw,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    return 0


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("image","source","weights","native","wave","isa","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--steps",type=int,default=8)
    parser.add_argument("--mtp",type=Path)
    parser.add_argument("--prompt",type=Path)
    parser.add_argument("--candidate-wave",type=Path)
    raise SystemExit(run(parser.parse_args()))
