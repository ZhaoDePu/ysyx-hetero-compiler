"""Lower C37's repeated projection to a two-tile load with two SRAM banks."""
import argparse
from collections import Counter
import json
from pathlib import Path
import struct

from firmware.gen2_npc.build import tma
from tools.c30.schedule import tc, transfer
from tools.c32.g64_tile import CFG, TC_OUT, WEIGHT
from tools.c33.quant_case import QUANT, vc_descriptor
from tools.c34.delta_micro import recurrence
from tools.c34.layers import asm
from tools.c37.abi import check_macro
from tools.vc_asm import disassemble
from tools.c37.abi import i2f
from tools.c37.recipe import Part

REPEATS=(133,134,138)
HOT=139
GQA=140
B4=1152
WEIGHT_TILE=0x20000
WEIGHT_BANK=0x40000
CFG_TILE=0x8000
CFG_BANK=0x10000
CFG_SLOTS=(CFG,CFG+CFG_TILE,CFG+CFG_BANK,CFG+CFG_BANK+CFG_TILE)
ADDRESS=(1<<48)-1
CACHED_DN=0x100
PAIR_CAST=0x190
EARLY_CAST=112
MASK22=(1<<22)-1


def word_list(desc):
    return struct.unpack("<8I",desc.to_bytes(32,"little"))


def decode(dictionary, payload):
    values=struct.unpack(f"<{len(dictionary)//4}I",dictionary)
    i=0

    def byte():
        nonlocal i
        v=payload[i]
        i+=1
        return v

    def value():
        pos=byte()
        if pos==255:
            pos=byte()|(byte()<<8)
        return values[pos]

    parts=[]
    while i<len(payload):
        kind=byte()
        if not kind:
            if i!=len(payload):
                raise ValueError("bytes follow recipe terminator")
            return parts+[Part(0)]
        if kind in REPEATS:
            fields=(byte(),value())
        elif kind==HOT:
            fields=(byte(),byte(),value())
        elif kind==GQA:
            fields=(byte(),)
        elif kind>=128:
            mask=byte()
            fields=tuple(value() if mask>>j&1 else 0 for j in range(8))
        else:
            fields=()
        parts.append(Part(kind,fields))
    raise ValueError("missing recipe terminator")


def dictionary_words(r):
    if r.kind==HOT:
        return r.words[2:]
    if r.kind==GQA:
        return ()
    return r.words


def encode(recipes):
    freq=Counter(v for rs in recipes for r in rs for v in dictionary_words(r) if v)
    # Zero is meaningful when a hot descriptor references binding zero.
    if any(r.kind==HOT and not r.words[2] for rs in recipes for r in rs):
        freq[0]=sum(r.kind==HOT and not r.words[2] for rs in recipes for r in rs)
    words=list(freq.most_common())
    index={k:i for i,(k,_) in enumerate(words)}

    def value(x):
        n=index[x]
        return bytes((n,)) if n<255 else b"\xff"+struct.pack("<H",n)

    enc=[]
    for rs in recipes:
        out=bytearray()
        for r in rs:
            kind=r.kind
            out.append(kind)
            if kind==HOT:
                out.extend(r.words[:2])
                out.extend(value(r.words[2]))
            elif kind==GQA:
                out.extend(r.words)
            elif kind in REPEATS:
                out.append(r.words[0])
                out.extend(value(r.words[1]))
            elif kind>=128:
                out.append(sum(1<<j for j,v in enumerate(r.words) if v))
                for v in r.words:
                    if v:
                        out.extend(value(v))
        enc.append(bytes(out))
    return struct.pack(f"<{len(words)}I",*(k for k,_ in words)),enc


def desc(r):
    return sum(v<<(32*i) for i,v in enumerate(r.words))


def tma_pair(groups, queue):
    pitch=groups*B4
    if not 1<=groups<=96 or pitch>WEIGHT_TILE or groups*192>CFG_TILE:
        raise ValueError("TC prefetch bank overflow")
    if queue==0:
        # The native walker accepts 4096 beats and takes its fast burst
        # path for one contiguous row; a two-plane LD0 disables it.
        return tma(0,0,WEIGHT,2*pitch//64)
    if queue!=1:
        raise ValueError("invalid prefetch queue")
    d=transfer("paired metadata",1,0,CFG,128,groups,B4,192).descriptor
    return d|(1<<126)|(pitch<<162)|(CFG_TILE<<208)


def tile(groups, bank, slot):
    w=WEIGHT+bank*WEIGHT_BANK+slot*groups*B4
    c=CFG+bank*CFG_BANK+slot*CFG_TILE
    job=tc("direct W4 tile",1,64,groups,
           dict(weight=[w,w+groups*B4],configuration=[c,c+groups*192],
                b0_stride_lines=18,b1_stride_lines=18),TC_OUT).descriptor
    return word_list((job&~(MASK22<<22))|(QUANT<<22))


def template(groups):
    b=bytearray(256)
    struct.pack_into("<III",b,0,groups*B4,groups,word_list(tma(0,0,WEIGHT,groups*B4//64))[3])
    for q in range(2):
        struct.pack_into("<8I",b,16+q*32,*word_list(tma_pair(groups,q)))
    for i in range(4):
        struct.pack_into("<8I",b,80+32*i,*tile(groups,i//2,i%2))
    first=vc_descriptor(PAIR_CAST,EARLY_CAST,TC_OUT,10,2)
    struct.pack_into("<8I",b,208,*word_list(first))
    return b


def rewrite(recipes, cast_entry=None, dn_entry=None):
    shapes=[]
    transformed=[]
    for stream in recipes:
        current=[]
        i=0
        while i<len(stream):
            r=stream[i]
            if r.kind==133:
                run=stream[i+1:i+4]
                if [p.kind for p in run]!=[128,129,131]:
                    raise ValueError("hot projection is missing its two loads and TC")
                count,pitch=r.words
                weight,scale,tcjob=map(desc,run)
                groups=1+((tcjob>>163)&1023)
                expected=transfer("legacy native weight",0,0,WEIGHT,
                    pitch if pitch<=65536 else B4,1 if pitch<=65536 else groups,
                    0 if pitch<=65536 else B4,0 if pitch<=65536 else B4).descriptor
                expected_cfg=tma_pair(groups,1)
                plane=(4095<<126)|(0xffffff<<162)|(0x3fffff<<208)
                if (not 1<=count<=252 or pitch!=groups*B4 or
                    tcjob!=desc(Part(131,tile(groups,0,0))) or
                    (weight&~ADDRESS)!=expected or (scale&~ADDRESS)!=(expected_cfg&~plane) or
                    (weight&ADDRESS)+16!=(scale&ADDRESS)):
                    raise ValueError("projection is incompatible with fixed native prefetch")
                if groups not in shapes:
                    shapes.append(groups)
                current.append(Part(HOT,(count,shapes.index(groups),weight&ADDRESS)))
                i+=4
                if cast_entry is not None:
                    left,right=stream[i:i+2]
                    a=vc_descriptor(cast_entry,count,TC_OUT,10,2)
                    if left.kind!=132 or right.kind!=132 or (desc(left),desc(right))!=(a,a+(64<<34)):
                        raise ValueError("projection must be followed by the two canonical I2F casts")
                    split=EARLY_CAST if count>EARLY_CAST else 0
                    tail=vc_descriptor(PAIR_CAST,count-split,TC_OUT+256*split,10,2)
                    current.append(Part(132,word_list(tail)))
                    i+=2
                continue
            if r.kind==132:
                d=desc(r)
                if dn_entry is not None and d&511==dn_entry and not (d>>66)&3:
                    current.append(Part(132,word_list((d&~511)|CACHED_DN)))
                    i+=1
                    continue
                if (d>>66)&1:
                    c=(d>>44)&MASK22
                    if c!=CFG+128 or not (d>>67)&1:
                        raise ValueError("hot scale fan-out requires the original dynamic scale layout")
                    for addr in CFG_SLOTS:
                        current.append(Part(132,word_list((d&~(MASK22<<44))|((addr+128)<<44))))
                    i+=1
                    continue
            current.append(r)
            i+=1
        transformed.append(current)
    return transformed,shapes


def labels(rom):
    tags={}
    for page in range(2):
        row=struct.unpack_from("<512I",rom,page*2048)
        end=max(i for i,v in enumerate(row) if v)+2
        start=0
        for at in range(end):
            if row[at]==0:
                tags[start+page*512]=(row[start:at+1],(at+1-start)*4)
                start=at+1
    return tags


def cached_recurrence():
    source=disassemble(recurrence(),{"original":0}).splitlines()[1:-1]
    if source[:3]!=["LOOP work","LOAD s0 0x0","LOAD s1 0x1"] or source.count("LOAD v1 0x3")!=2:
        raise ValueError("DN key cache requires the frozen two-pass callback")
    fill=["LOOP 1","LOOP 8","LOAD v1 3","ROWSTORE v1 0 0","AGAIN","AGAIN"]
    body=["ROWLOAD v1 0 0" if line=="LOAD v1 0x3" else line for line in source[3:]]
    return asm("cached_dn",fill+source[1:3]+source[:1]+body)


def vc_rewrite(rom):
    pages=labels(rom)
    cast=next(pc for pc,(words,_) in pages.items() if i2f(0,0) in words)
    base=recurrence()
    dn=next(pc for pc,(words,_) in pages.items()
            if struct.pack(f"<{len(words)}I",*words)==base)
    if any(pc+size//4>CACHED_DN for pc,(_,size) in pages.items() if pc<512):
        raise ValueError("native entries must append to vacant page 0")
    paired_cast=(struct.pack("<3I",0x50000100,0x50000002,0x10000000)
                 +struct.pack("<4I",i2f(0,0),0x20000000,0x60000000,0x60000000)+bytes(4))
    cached=cached_recurrence()
    check_macro(cached)
    check_macro(paired_cast)
    if CACHED_DN+len(cached)//4>PAIR_CAST or PAIR_CAST+len(paired_cast)//4>512:
        raise ValueError("VC macro crosses the next entry or page")
    result=bytearray(rom)
    result[4*CACHED_DN:4*CACHED_DN+len(cached)]=cached
    result[4*PAIR_CAST:4*PAIR_CAST+len(paired_cast)]=paired_cast
    return result,cast,dn


def convert(source, out):
    out.mkdir()
    dictionary=(source/"dictionary.bin").read_bytes()
    names=[name for name in ("dn","attn","head","history") if (source/(name+".recipe")).is_file()]
    rom,cast,dn=vc_rewrite((source/"vc.bin").read_bytes())
    streams=[decode(dictionary,(source/(n+".recipe")).read_bytes()) for n in names]
    lowered,groups=rewrite(streams,cast,dn)
    dictionary,encoded=encode(lowered)
    for name,payload in zip(names,encoded,strict=True):
        (out/(name+".recipe")).write_bytes(payload)
    (out/"dictionary.bin").write_bytes(dictionary)
    (out/"vc.bin").write_bytes(rom)
    (out/"hot.bin").write_bytes(b"".join(template(g) for g in groups))
    context=json.loads((source/"case.json").read_bytes())
    context["turbo_groups"]=groups
    (out/"case.json").write_text(json.dumps(context,indent=2)+"\n")
    for path in source.iterdir():
        if path.name not in {"npc.bin","npc.elf","tcm.json","load.bin","vc.bin","case.json","dictionary.bin"} and path.suffix!=".recipe":
            (out/path.name).symlink_to(path.resolve())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    convert(a.source,a.out)
