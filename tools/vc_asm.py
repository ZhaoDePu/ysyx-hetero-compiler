"""Assemble, disassemble, and validate little-endian Wave 2B VC v1.0 words."""
import argparse
import json
from pathlib import Path
import re
import struct

NAMES=("END","LOAD","STORE","EXEC","CONST","LOOP","AGAIN","ROWLOAD","ROWSTORE",
       "QSUM","MASK","SKIPZ","TOPK")
# Encoding is from a12_vc_exec.sv. LOOP=256 selects work_count.
FIELDS=((), ("r24","u8"),("r24","u8"),("r24","r20","r16","r12","u8:4","u5:3","u3:2"),
        ("r24","u16"),("u9",),(),("r24","u15:1","u8:3"),("r24","u15:1","u8:3"),
        ("r20",),("s24","u16:1"),("r24","u8"),("r24","r20","r16","r12","u2"))
IMPLICIT={9:10<<8}


def fields(op):
    for f in FIELDS[op]:
        if f[0]=="r":
            yield int(f[1:]),4,"r"
        elif f[0]=="s":
            yield int(f[1:]),3,"s"
        elif ":" in f:
            off,width=map(int,f[1:].split(":"))
            yield off,width,False
        else:
            yield 0,int(f[1:]),False


def encode(line):
    name,*args=line.split()
    if name not in NAMES:
        raise ValueError(f"unknown instruction {name}")
    op=NAMES.index(name)
    fs=list(fields(op))
    if len(args)!=len(fs):
        raise ValueError(f"{name}: expected {len(fs)} operands")
    word=(op<<28)|IMPLICIT.get(op,0)
    for arg,(off,width,reg) in zip(args,fs):
        if reg:
            if not re.fullmatch("[vs][0-7]",arg):
                raise ValueError(f"bad register {arg}")
            if reg=="s" and arg[0]!="s":
                raise ValueError(f"{name}: expected scalar register")
            value=int(arg[1])+8*(arg[0]=="s" and reg=="r")
        elif name=="LOOP" and arg=="work":
            value=256
        else:
            value=int(arg,0)
        if not 0<=value<1<<width:
            raise ValueError(f"{name}: operand out of range")
        word|=value<<off
    check_word(word)
    return word


def check_word(w):
    op=w>>28
    if not 0<=op<len(NAMES):
        raise ValueError("reserved opcode")
    name=NAMES[op]
    allowed=sum(((1<<width)-1)<<off for off,width,_ in fields(op))
    fixed=IMPLICIT.get(op,0)
    if w&0x0fffffff&~(allowed|fixed) or (w&fixed)!=fixed:
        raise ValueError(f"{name}: reserved bits")
    if name=="LOOP" and not 1<=w&511<=256:
        raise ValueError("invalid loop count")
    if name in ("ROWLOAD","ROWSTORE") and w&(1<<27):
        raise ValueError("row operations need vector registers")
    if name in ("ROWLOAD","ROWSTORE") and (w&0x8700)<0x8000 and w&0x700:
        raise ValueError("row chunk needs static mode")
    if name in ("CONST","SKIPZ") and not w&(1<<27):
        raise ValueError(f"{name}: use scalar operand")
    if name=="TOPK" and ((w&3)>2 or (w&0x00888000)):
        raise ValueError("invalid Top-K mode or scalar index bits")


def validate(words, entries):
    if not words or len(words)>256 or not entries or list(entries.values())[0]!=0:
        raise ValueError("empty library, size >1 KiB, or missing entry zero")
    starts=list(entries.values())
    if starts!=sorted(set(starts)) or not 0<=starts[-1]<len(words):
        raise ValueError("invalid entry addresses")
    for start,end in zip(starts,starts[1:]+[len(words)]):
        stack=[]
        levels={}
        for pc in range(start,end):
            w=words[pc]
            check_word(w)
            levels[pc]=tuple(stack)
            op=w>>28
            if op==5:
                stack.append(pc)
            if op==6:
                if not stack:
                    raise ValueError(f"AGAIN outside loop at {pc}")
                stack.pop()
            if len(stack)>2 or (op==0)!=(pc==end-1) or (op==0 and stack):
                raise ValueError(f"loop/termination violation at {pc}")
        for pc in range(start,end):
            if words[pc]>>28==11:
                dest=pc+1+(words[pc]&255)
                if dest not in levels or levels[dest]!=levels[pc]:
                    raise ValueError(f"skip escapes routine or loop at {pc}")


def assemble(source):
    labels={}
    words=[]
    for i,raw in enumerate(source.splitlines(),1):
        line=raw.split("#",1)[0].strip()
        if not line:
            continue
        try:
            if line.startswith("@"):
                label=line[1:]
                if not re.fullmatch("[A-Za-z_]\\w*",label) or label in labels:
                    raise ValueError("invalid or duplicate entry")
                labels[label]=len(words)
            else:
                words.append(encode(line))
        except ValueError as exc:
            raise ValueError(f"line {i}: {exc}") from exc
    validate(words,labels)
    return struct.pack(f"<{len(words)}I",*words),labels


def disassemble(blob, entries):
    if len(blob)%4:
        raise ValueError("partial microcode word")
    words=list(struct.unpack(f"<{len(blob)//4}I",blob))
    validate(words,entries)
    labels={pc:name for name,pc in entries.items()}
    lines=[]
    for i,w in enumerate(words):
        op=w>>28
        name=NAMES[op]
        if i in labels:
            lines.append("@"+labels[i])
        args=[]
        for off,width,reg in fields(op):
            value=(w>>off)&((1<<width)-1)
            args.append(("s" if reg=="s" or value&8 else "v")+str(value&7) if reg else
                        "work" if name=="LOOP" and value==256 else hex(value))
        lines.append(" ".join([name,*args]))
    return "\n".join(lines)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("assemble","disassemble","check"))
    p.add_argument("input",type=Path)
    p.add_argument("entries",type=Path)
    p.add_argument("output",type=Path,nargs="?")
    a=p.parse_args()
    if a.action=="assemble":
        if a.output is None: p.error("assembly requires an output path")
        blob,entries=assemble(a.input.read_text())
        a.output.write_bytes(blob)
        a.entries.write_text(json.dumps(entries,indent=2)+"\n")
    else:
        blob=a.input.read_bytes()
        entries=json.loads(a.entries.read_text())
        result=disassemble(blob,entries)
        if a.action=="disassemble":
            if a.output is None: p.error("disassembly requires an output path")
            a.output.write_text(result)
    print(f"{len(blob)} bytes, {len(entries)} entries")


if __name__=="__main__":
    main()
