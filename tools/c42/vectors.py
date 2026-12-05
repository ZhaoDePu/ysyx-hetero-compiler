"""Independent scalar IEEE/ScaleMAC fixtures and C99 DUT checker."""
import argparse
import ctypes as ct
import json
from math import copysign, inf, isfinite, isnan
from pathlib import Path
from random import Random
import struct


HI=(1<<47)-1
LO=-(1<<47)


def bits(x):
    if isnan(x):
        return 0x7fc00000
    try:
        return struct.unpack("<I",struct.pack("<f",x))[0]
    except OverflowError:
        return 0xff800000 if x<0 else 0x7f800000


def f(u):
    return struct.unpack("<f",struct.pack("<I",u))[0]


def add(a,b):
    return bits(f(a)+f(b))


def mul(a,b):
    return bits(f(a)*f(b))


def dot(a,b):
    unroll=[mul(x,y) for x,y in zip(a,b,strict=True)]
    if len(unroll)!=16:
        raise ValueError("DOT16 geometry")
    while len(unroll)>1:
        unroll=[add(x,y) for x,y in zip(unroll[::2],unroll[1::2],strict=True)]
    return unroll[0]


def ordered_dot(a,b):
    total=0
    for j in range(0,len(a),16):
        total=add(total,dot(a[j:j+16],b[j:j+16]))
    return total


def signround(x):
    return int(copysign(1,x))*int(abs(x)+0.5)


def quant(data):
    x=[f(w) for w in data]
    if not all(isfinite(v) for v in x):
        raise ValueError("nonfinite quantizer domain")
    q=[max(-2147483584,min(2147483584,signround(v*65536))) for v in x]
    step=max(1,(max(map(abs,q))+63)//127)
    vals=[min(127,(abs(v)+step//2)//step)*(-1 if v<0 else 1) for v in q]
    return vals,struct.unpack("<H",struct.pack("<e",step/65536))[0]


def half(bits_):
    exp=bits_>>10
    return ((bits_&1023)+(1024 if exp else 0))*16, (exp-15 if exp else -14)


def term(dotprod,act,weight):
    a,e=half(act); w,ew=half(weight)
    p=a*w
    hi=p>>29
    mant=(p+(8192<<hi))>>(14+hi)
    bump=mant>=32768
    if bump: mant=16384
    shift=-2-e-ew-hi-int(bump)
    raw=abs(dotprod)*mant
    if shift>=40:
        raw=0
    elif shift>0:
        raw=(raw+(1<<(shift-1)))>>shift
    elif shift<0:
        raw=min(raw<<(-shift),1<<48)
    return -raw if dotprod<0 else raw


def tc(row,w,meta,n,k):
    x=[quant(row[j:j+64]) for j in range(0,k,64)]
    outputs=[]; clip=0
    for col in range(n):
        a=0
        for g,(act,asc) in enumerate(x):
            b=(col//16)*(k//64)+g
            lane=col%16
            scale=struct.unpack_from("<H",meta,b*40+lane*2)[0]
            zp=(meta[b*40+32+lane//2]>>(4*(lane&1)))&15
            raw=0
            for j,v in enumerate(act):
                packed=w[b*512+(j//4)*32+lane*2+(j%4)//2]
                raw+=(((packed>>(4*(j&1)))&15)-zp)*v
            acc=a+term(raw,asc,scale)
            a=min(HI,max(LO,acc))
            clip+=a!=acc
        outputs.append(min((1<<31)-1,max(-(1<<31),a)))
    return outputs,clip


def run_dne(case):
    previous=list(case["old"]) if not case["state_zero"] else [0]*128
    output=[]
    visible=list(case["shadow_initial"])
    for i,(k,q,v,alpha,beta) in enumerate(case["steps"]):
        d=mul(beta,add(v,mul(alpha,ordered_dot(previous,k))^0x80000000))
        previous=[add(mul(s,alpha),mul(z,d)) for s,z in zip(previous,k,strict=True)]
        output.append(ordered_dot(previous,q))
        if case["commit"] and i+1==case["prefix"]:
            visible=previous
    return visible,output


def top(scores,keep):
    return sorted((i for i,x in enumerate(scores) if not isnan(f(x))),
                  key=lambda i:(-f(scores[i]),i))[:keep]


def data():
    rng=Random(42017)
    w=bytearray()
    md=bytearray()
    n,k=32,256
    for block in range(n//16):
        for g in range(k//64):
            w.extend(rng.randrange(256) for _ in range(512))
            scales=[0.03125,0.15625,65504.0,65504.0]
            md.extend(struct.pack("<16e",*[scales[g] if j%3 else 2**-24 for j in range(16)]))
            zp=[(g+block+j)%16 for j in range(16)]
            md.extend(zp[i]|(zp[i+1]<<4) for i in range(0,16,2))
    act=[[bits(rng.uniform(-cap,cap)) for j in range(k)] for cap in (.4,1,8192,32768)]
    flex=[]
    for m in (1,2,4):
        groups=[tc(x,w,md,n,k) for x in act[:m]]
        flex.append(dict(m=m,n=n,k=k,activations=act[:m],w4_hex=w.hex(),meta_hex=md.hex(),
                         output_s32=[x[0] for x in groups],saturated_groups=sum(x[1] for x in groups)))

    def block(c):
        return [bits(rng.uniform(-c,c)) for _ in range(128)]

    simple=[(block(.1),block(.5),bits(.3),bits(.7),bits(.6)) for _ in range(4)]
    corner=list(simple)
    ke=list(corner[0][0]);query=list(corner[0][1])
    ke[:5]=[0x80000000,1,0x80000001,0x007fffff,0x7fc12345]
    query[0]=0x80000000
    corner[0]=(ke,query,0x80000000,bits(.75),bits(.6))
    signed=[[0]*128,[0x80000000]*128,0x80000000,bits(1.0),bits(1.0)]
    subnormal=[[0]*128,[bits(1.0)]*128,0,bits(1.0),bits(1.0)]
    dne=[]
    for m,prefix,zero,commit,label in (
        (1,1,False,True,"nonzero-history"),(1,1,True,True,"cold"),
        (1,1,False,True,"explicit-zero"),(2,1,False,True,"partial-m2"),
        (4,2,False,True,"partial-m4"),(4,4,False,True,"all-m4"),
        (4,0,False,True,"no-confirmed-prefix"),(4,3,False,False,"epoch-or-B-reject"),
        (1,1,False,True,"nan-propagation"),(1,1,True,True,"cold-special"),
        (1,1,False,True,"negative-zero"),(1,1,False,True,"subnormal")):
        steps=(corner if label in ("nan-propagation", "cold-special") else simple)[:m]
        old=[0]*128 if zero or label=="explicit-zero" else block(.4)
        if label=="negative-zero":
            steps=[signed];old=[0x80000000]*128
        if label=="subnormal":
            steps=[subnormal];old=[1,0x007fffff,0x80000001]+[0]*125
        obj=dict(label=label,m=m,prefix=prefix,state_zero=zero,commit=commit,
                 old=old,steps=steps,shadow_initial=[0x7fa12345]*128)
        obj["committed"],obj["o"]=run_dne(obj)
        dne.append(obj)
    if dne[1]["committed"]!=dne[2]["committed"] or dne[1]["o"]!=dne[2]["o"]:
        raise AssertionError("zero state differs")
    # Mixed-scale signed edge cases are also exercised by the standalone C DUT.
    l=block(.3)[:64];r=block(.8)[:64];res=[add(x,y) for x,y in zip(l,r,strict=True)]
    q,s=quant(res)
    scores=[bits(rng.randrange(-4,4)) for _ in range(34)]
    scores[1]=scores[20]=bits(8)
    scores[0]=0x7fc00122
    epi=dict(left=l,right=r,residual=res,sumsq=ordered_dot(res,res),a8=q,scale=s,
             scores=scores,top1=top(scores,1),top16=top(scores,16))
    return dict(schema="Gen3 component-side vectors, no macro opcode wire claims",
                scale_fold_counterexample=dict(terms=[HI,10,-10],
                    ordered=HI-10,reassociated=HI,saturation_is_not_associative=True),
                flex=flex,dne=dne,epilogue=epi)


def check(doc, library=None):
    for v in doc["flex"]:
        if tc_all(v)!=v["output_s32"]:
            raise ValueError("Flex-TC expectation differs")
    for v in doc["dne"]:
        if run_dne(v)!=(v["committed"],v["o"]):
            raise ValueError("DNE expectation differs")
    e=doc["epilogue"]
    res=[add(x,y) for x,y in zip(e["left"],e["right"],strict=True)]
    if (res!=e["residual"] or quant(res)!=(e["a8"],e["scale"])
        or ordered_dot(res,res)!=e["sumsq"] or top(e["scores"],16)!=e["top16"]
        or top(e["scores"],1)!=e["top1"]):
        raise ValueError("epilogue expectation differs")
    if library:
        check_c(doc,library)


def tc_all(v):
    return [tc(x,bytes.fromhex(v["w4_hex"]),bytes.fromhex(v["meta_hex"]),v["n"],v["k"])[0]
            for x in v["activations"]]


def check_c(doc,path):
    lib=ct.CDLL(str(path.resolve()))
    P=ct.c_void_p; U=ct.c_uint; word=ct.c_uint32
    for name,args,ret in (
        ("tc_w4",[P,P,U,U,U,P,P,P],ct.c_int),("residual",[word,word],word),
        ("sumsq",[P,U],word),("quant64",[P,P,P],ct.c_int),("topk",[P,U,U,P],U),
        ("dne_row",[P,P,P,P,P,P,U,U,ct.c_int,ct.c_int,P,P],ct.c_int)):
        fn=getattr(lib,"gen3_"+name);fn.argtypes=args;fn.restype=ret

    def words(x):
        return (word*len(x))(*x)
    for v in doc["flex"]:
        raw=words(sum(v["activations"],[]))
        result=(ct.c_int32*(v["m"]*v["n"]))()
        a=(ct.c_uint64*3)()
        if (lib.gen3_tc_w4(bytes.fromhex(v["w4_hex"]),bytes.fromhex(v["meta_hex"]),
            v["n"],v["k"],v["m"],raw,result,a)
            or list(result)!=sum(v["output_s32"],[]) or a[1]!=v["saturated_groups"]):
            raise ValueError("C99 TC mismatch")
    for v in doc["dne"]:
        k,q,val,e,b=map(list,zip(*v["steps"],strict=True))
        saved=words(v["shadow_initial"]);ret=(word*v["m"])()
        if (lib.gen3_dne_row(words(v["old"]),words(sum(k,[])),words(sum(q,[])),
            words(val),words(e),words(b),v["m"],v["prefix"],int(v["state_zero"]),
            int(v["commit"]),saved,ret) or list(saved)!=v["committed"] or list(ret)!=v["o"]):
            raise ValueError("C99 DNE mismatch: "+v["label"])
    e=doc["epilogue"]
    res=[lib.gen3_residual(x,y) for x,y in zip(e["left"],e["right"],strict=True)]
    q=(ct.c_int8*64)();scale=ct.c_uint16()
    ids=(word*16)()
    for keep in (1,16):
        if lib.gen3_topk(words(e["scores"]),len(e["scores"]),keep,ids)!=keep or list(ids)[:keep]!=e[f"top{keep}"]:
            raise ValueError("C99 top-k mismatch")
    if (res!=e["residual"] or lib.gen3_sumsq(words(res),len(res))!=e["sumsq"]
        or lib.gen3_quant64(words(res),q,ct.byref(scale)) or list(q)!=e["a8"]
        or scale.value!=e["scale"]):
        raise ValueError("C99 epilogue mismatch")


def hexwords(path,field,width=8):
    mask=(1<<(4*width))-1
    path.write_text("".join(f"{x&mask:0{width}x}\n" for x in field))


def emit(path, doc):
    path.mkdir()
    (path/"vectors.json").write_text(json.dumps(doc,indent=2)+"\n")
    for v in doc["flex"]:
        tag=f"flex-m{v['m']}"
        hexwords(path/f"{tag}-activation.hex",sum(v["activations"],[]))
        hexwords(path/f"{tag}-weight.hex",bytes.fromhex(v["w4_hex"]),2)
        hexwords(path/f"{tag}-scale-zp.hex",bytes.fromhex(v["meta_hex"]),2)
        hexwords(path/f"{tag}-s32.hex",sum(v["output_s32"],[]))
    for v in doc["dne"]:
        tag=v["label"]
        material=v["old"]+sum((k+q+[z,a,b] for k,q,z,a,b in v["steps"]),[])
        hexwords(path/f"dne-{tag}-in.hex",material)
        hexwords(path/f"dne-{tag}-gold.hex",v["committed"]+v["o"])
    e=doc["epilogue"]
    for label,w in (("left",8),("right",8),("residual",8),("a8",2),
                    ("scores",8),("top1",8),("top16",8)):
        hexwords(path/f"epi-{label}.hex",e[label],w)
    hexwords(path/"epi-sumsq-scale.hex",[e["sumsq"],e["scale"]])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    p.add_argument("--generate",action="store_true")
    p.add_argument("--library",type=Path)
    a=p.parse_args()
    d=data() if a.generate else json.loads((a.path/"vectors.json").read_bytes())
    check(d,a.library)
    if a.generate: emit(a.path,d)
    print("Gen3 independent vector replay PASS")
