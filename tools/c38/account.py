"""Attribute every accepted ctx=1 command to its projection or operator."""
from collections import Counter

from tools.c31.layer_table import HEADER, LAYER
from tools.c38.schedule import EARLY_CAST, decode, desc

PROJECTIONS={
    "DeltaNet":("QKV","Z","beta","alpha","O","gate","up","down"),
    "Attention":("Q","K","V","O","gate","up","down"),
    "Head":("tied LM Head",),
}


def describe_stage(parts, kind, vc):
    count=Counter()
    i=0
    while i<len(parts):
        row=parts[i]
        if row.kind in (133,139):
            n=row.words[0]
            symbol=row.words[2] if row.kind==139 else parts[i+1].words[0]
            which=(symbol>>26)-10
            if not 0<=which<len(PROJECTIONS[kind]):
                raise ValueError("projection binding outside C31L stage")
            label=kind+" "+PROJECTIONS[kind][which]
            if row.kind==133:
                count[label]+=3*n
                i+=4
                count[label]+=3
                i+=5     # both casts, fence, writeback, fence
            else:
                count[label]+=n+2*((n+1)//2)+int(n>EARLY_CAST)
                i+=1
                count[label]+=2
                i+=4     # the remaining cast, fence, writeback, fence
            continue
        if row.kind in (134,138):
            if row.kind==134:
                count["GQA repeated tile"]+=3*row.words[0]
            i+=4
            continue
        if row.kind>=132:
            word=desc(row)
            code=1024 if (word>>66)&1 else (word&511)+512*((word>>67)&1)
            count[vc[code]]+=1
        elif row.kind>=128:
            count[("Other LD0", "Other LD1", "Other ST", "Other TC")[row.kind-128]]+=1
        i+=1
    return dict(count)


def groups(folder,vc):
    table=(folder/"C31L.bin").read_bytes()
    h=HEADER.unpack_from(table)
    dictionary=(folder/"dictionary.bin").read_bytes()
    parts=[decode(dictionary,(folder/f"{r}.recipe").read_bytes()) for r in ("dn","attn","head")]
    stages=[]
    for i,kind in enumerate([LAYER.unpack_from(table,h[3]+i*LAYER.size)[1] for i in range(24)]+[2]):
        stages.append(describe_stage(parts[kind],("DeltaNet","Attention","Head")[kind],vc))
    total=Counter()
    for layer in stages:
        total.update(layer)
    return dict(stages=stages,total=dict(total))
