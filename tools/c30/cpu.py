"""Execute the emitted dense image on an independent CPU backend and compare C26."""
import argparse
import ast
import ctypes as ct
import json
from pathlib import Path
import re

import numpy as np

from tools.c26.evaluate import pick
from tools.c26.reference import Model, State, Weight, PREFIX
from tools.c28.decode_gold import checked, digest, state_bytes
from tools.c29.ps_trace import live


class Dense(Weight):
    def __init__(self, source, pack, lib):
        super().__init__(source,pack,lib)
        if self.meta["schema"]!="C30Gen21Dense/1" or len(self.mem)!=self.meta["bytes"]:
            raise ValueError("native dense pack identity or size")
        self.lib.c30_native_project.argtypes=[ct.c_void_p]+[ct.c_uint]*4+[ct.c_void_p]*2
        self.lib.c30_native_project.restype=None
        self.lib.c30_native_embed.argtypes=[ct.c_void_p]+[ct.c_uint]*5+[ct.c_void_p]
        self.lib.c30_native_embed.restype=None

    def native_matrix(self,key):
        m=self.meta["matrices"][key]
        if not 4096<=m["offset"]<m["end"]<=len(self.mem):
            raise ValueError("invalid tensor range")
        return self.base+m["offset"],m["rows"],m["cols"],m["group"],int(self.meta["format"]==2)

    def project(self,key,x):
        n=self.native_matrix(key)
        x=np.ascontiguousarray(x,dtype=np.float32)
        result=np.empty(n[1],np.float32)
        self.lib.c30_native_project(*n,x.ctypes.data,result.ctypes.data)
        return result

    def embed(self,token):
        rec=self.native_matrix(PREFIX+"embed_tokens.weight")
        if not 0<=token<rec[1]:
            raise ValueError("out-of-vocabulary token")
        result=np.empty(rec[2],np.float32)
        self.lib.c30_native_embed(*rec,token,result.ctypes.data)
        return result


def verify_trace(model,trace):
    s=State()
    snaps={}
    for item in trace["steps"]:
        h,logit=model.step(item["input"],s)
        if digest(h)!=item["hidden_sha256"] or digest(logit)!=item["logits_sha256"]:
            raise AssertionError("dense output differs from C26 compact")
        if state_bytes(s)!=item["state"] or int(logit.argmax())!=item["next"]:
            raise AssertionError("dense state or greedy drift")
        snaps[s.pos]=(s.snapshot(),item["next"])
    # C29 trials are stored newest-first; restoring then replaying does not
    # require resurrecting a suffix discarded in an earlier iteration.
    verified=0
    for t in trace["mtp"]:
        tail=t["published"]["kv_tail"]
        before=tail-(2 if t["accepted"] else 1)
        snap,first=snaps[before]
        s.restore(snap)
        _,logit=model.step(first,s)
        if int(logit.argmax())!=t["target"]:
            raise AssertionError("C26 verifier disagrees with dense")
        if t["accepted"]:
            model.step(t["proposal"],s)
        if state_bytes(s)!=t["state"]:
            raise AssertionError("dense commit/reject recovery mismatch")
        verified+=1
    return verified


def safe_fib(text):
    block=re.search(r"```(?:python)?\s*(.*?)```",text,re.S)
    tree=ast.parse(block[1] if block else text)
    functions=[node for node in tree.body if isinstance(node,ast.FunctionDef)]
    if len(functions)!=1:
        raise ValueError("expected one fib function")
    f=functions[0]
    tree.body=[f]
    if f.name!="fib" or f.decorator_list or f.args.posonlyargs or f.args.kwonlyargs or f.args.vararg or f.args.kwarg or f.args.defaults or [a.arg for a in f.args.args]!=["n"]:
        raise ValueError("unexpected fib signature")
    allowed=(ast.Module,ast.FunctionDef,ast.arguments,ast.arg,ast.Return,ast.For,ast.Assign,ast.If,ast.Call,ast.Expr,
             ast.Constant,ast.Name,ast.Load,ast.Store,ast.Tuple,ast.BinOp,ast.Add,ast.Sub,ast.Compare,
             ast.Lt,ast.LtE,ast.Eq,ast.Gt,ast.GtE,ast.USub,ast.UnaryOp,ast.IfExp)
    nodes=list(ast.walk(tree))
    if len(nodes)>100 or any(not isinstance(n,allowed) for n in nodes):
        raise ValueError("unapproved fib syntax")
    for n in nodes:
        if isinstance(n,ast.Call) and (not isinstance(n.func,ast.Name) or n.func.id!="range" or n.keywords):
            raise ValueError("unsupported fib builtin")
        if isinstance(n,ast.Name) and (n.id.startswith("_") and n.id!="_" or n.id=="range" and isinstance(n.ctx,ast.Store)):
            raise ValueError("invalid local")
        if isinstance(n,ast.Constant) and not (isinstance(n.value,str) or type(n.value)==int and abs(n.value)<=1000):
            raise ValueError("unsupported literal")
    if sum(isinstance(n,ast.For) for n in nodes)!=1 or not any(
            isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Tuple)
            and len(n.targets[0].elts)==2 for n in nodes):
        raise ValueError("expected two-variable iterative recurrence")
    def bounded(*args):
        r=range(*args)
        if len(r)>256:
            raise ValueError("fib loop is unbounded")
        return r
    env={"__builtins__":{},"range":bounded}
    exec(compile(tree,"fib","exec"),env)
    return [dict(input=x,actual=env["fib"](x),expected=y) for x,y in zip((0,1,2,5,10,15),(0,1,1,5,55,610))]


def fibonacci(model,source,pr,out,archive):
    from tokenizers import Tokenizer
    from tools.c26.evaluate import prefill
    tok=Tokenizer.from_file(str(source/"tokenizer.json"))
    prompt=f'<|im_start|>user\n{pr["prompt"]}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    ids=tok.encode(prompt,add_special_tokens=False).ids
    stops=tuple(tok.token_to_id(t) for t in ("<|endoftext|>","<|im_end|>"))
    st,_,_,value=prefill(model,ids)
    gold=np.load(archive/"fib.first.npy",allow_pickle=False)
    checked(value,gold)
    tokens=[]
    for i in range(pr["maximum"]):
        t=pick(value,stops,i>=pr["minimum"])
        tokens.append(t)
        if t in stops or i+1==pr["maximum"]:
            break
        _,value=model.step(t,st)
    text=tok.decode(tokens,skip_special_tokens=True)
    out.joinpath("fib.txt").write_text(text,encoding="utf-8")
    out.joinpath("fib.ids").write_text("\n".join(map(str,tokens))+"\n")
    prior=[int(x) for x in (archive/"fib.ids").read_text().split()]
    tests=safe_fib(text)
    result=dict(prompt_ids=ids,live_output_tokens=len(tokens),c26_match=tokens==prior,
                tests=tests,passed=sum(x["actual"]==x["expected"] for x in tests))
    if result["passed"]!=6 or not result["c26_match"]:
        raise AssertionError("fib hard gate")
    out.joinpath("fib.json").write_text(json.dumps(result,indent=2)+"\n")
    print("C30_FIB_PASS 6/6 and C26",len(tokens),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("c26","c28","packed","library","relay","out"):
        p.add_argument(k,type=Path)
    p.add_argument("model",choices=("0.8B","2B"))
    p.add_argument("--format",type=int,choices=(1,2),default=1)
    p.add_argument("--fib",type=Path)
    a=p.parse_args()
    size,f=a.model,a.format
    source=a.c26/"source"/size
    compact=a.c26/"models"/size/f"f{f}.vpack"
    packed=a.packed/f"{size}-f{f}-gen21.bin"
    a.out.mkdir(parents=True,exist_ok=True)
    orig=Model(Weight(source,compact,a.library))
    native=Model(Dense(source,packed,a.library))
    if a.fib:
        assert size=="2B" and f==1
        pr=next(x for x in json.loads(a.fib.read_bytes()) if x["name"]=="fib")
        fibonacci(native,source,pr,a.out,a.c26/"eval"/size/"f1")
        return
    if f==1:
        path=a.c28/"decode/plans"/f"{size}-f1-ctx128-k0.json"
        plan=json.loads(path.read_bytes())
        live(native,plan,a.relay,a.out,8)
        trace=json.loads((a.out/"trace.json").read_bytes())
        result=dict(greedy=trace["greedy"],m1_state_kv_dn_conv_byte_exact=True,steps=len(trace["steps"]),
                    independent_mtp_commits=verify_trace(orig,trace),native_mtp_accept=trace["natural_accepts"],
                    native_mtp_reject=trace["natural_rejects"],failed_B_safe=True,old_epoch_safe=True)
    else:
        s1,s2=State(),State()
        tokens=[]
        for token in (248045,872):
            a1,l1=native.step(token,s1)
            a2,l2=orig.step(token,s2)
            checked(a1,a2);checked(l1,l2)
            if state_bytes(s1)!=state_bytes(s2):
                raise AssertionError("MXFP4 state drift")
            tokens.append(int(l1.argmax()))
        result=dict(two_native_prefill_outputs=tokens,steps=2,m1_state_kv_dn_conv_byte_exact=True)
    (a.out/"native-result.json").write_text(json.dumps(result,indent=2)+"\n")
    print("C30_NATIVE_CPU_PASS",size,f,flush=True)


if __name__=="__main__":
    main()
