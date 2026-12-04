"""Frozen VC reduction of all four C31L vocabulary windows and their global winner."""
import argparse
import struct
from pathlib import Path

import numpy as np

from tools.c31.layer_table import HEADER as DIR
from tools.c33.quant_case import fixture
from tools.c34.execution import LayerGraph, RESULT
from tools.c34.layers import asm

WIN = 65536
VOCAB = 248320
TAG = 1 << 20
LOCAL = 0x10000


def pick():
    return [
        "EXEC s4 s0 s2 s0 5 0 0",
        "EXEC s5 s0 s4 s0 11 0 0", "EXEC s6 s2 s4 s0 11 0 0",
        "EXEC v4 s1 s5 s0 14 0 0", "EXEC v5 s3 s6 s0 14 0 0",
        "EXEC v4 v4 v5 s0 5 0 0", "EXEC s1 v4 s0 s0 8 0 0",
        "EXEC s0 s0 s2 s0 5 0 0",
    ]


def finish():
    return [
        "STORE s0 3", "STORE s1 4", "LOAD s4 5", "CONST s5 0x0010",
        "EXEC s2 s1 s4 s5 4 0 0",
        "LOAD v0 6", "EXEC v0 s0 v0 s0 14 0 0",
        "LOAD v1 7", "EXEC v1 s2 v1 s0 14 0 0",
        "EXEC v0 v0 v1 s0 3 0 0", "STORE v0 2",
    ]


def code():
    start=["CONST s0 0xff80", "CONST s1 0"]
    runs=asm("vocab_window",start+[
        "LOOP work", "LOOP 32", "LOAD v0 0", "LOAD v1 1", "EXEC s2 v0 s0 s0 8 0 0",
        "EXEC v0 v0 s2 s0 11 0 0", "EXEC v1 v1 v0 s0 14 0 0", "EXEC s3 v1 s0 s0 8 0 0",
    ]+pick()+["AGAIN","AGAIN"]+finish())
    tail=asm("merge_windows",start+[
        "LOOP work", "LOAD s2 0", "LOAD s3 1",
    ]+pick()+["AGAIN"]+finish())
    return runs+tail,len(runs)//4


def setup(g, size, base=LOCAL):
    minus = struct.pack("<I",0xffffffff).ljust(64,b"\0")
    left=struct.pack("<16I",0,*([1]*15))
    right=struct.pack("<16I",1,0,*([1]*14))
    for i, data in enumerate((minus,left,right),5):
        g.tma(1,g.external(data),base+i*size,64)


def winner(g, logits, begin, size, base=LOCAL):
    at = int(np.argmax(logits))
    score = logits[at].tobytes()
    ident = struct.pack("<I",begin+at)
    row=g.output((score+ident).ljust(64,b"\0"))
    vals=g.output(score.ljust(64,b"\0"))
    tags=g.output(struct.pack("<I",TAG-begin-at).ljust(64,b"\0"))
    for i, addr in enumerate((row,vals,tags),2):
        g.tma(2,addr,base+i*size,64)
    g.sync(4)
    return {"index": begin+at,"pair_ddr":row,"score":vals,"tag":tags}


def build(table, scores, obj, out, ties):
    table_bytes=table.read_bytes()
    meta=DIR.unpack_from(table_bytes)
    if meta[0]!=b"C31L" or meta[1]!=1 or struct.unpack_from("<II",table_bytes,meta[6])!=(0,WIN):
        raise ValueError("expected C31L with four vocabulary windows")
    x=np.ascontiguousarray(np.load(scores,allow_pickle=False),"<f4").copy()
    if x.shape!=(VOCAB,) or not np.isfinite(x).all():
        raise ValueError("expected finite real-model logits")
    if ties:
        x[[65534,65542,196620]]=np.float32(x.max()+1)
    g=LayerGraph(None)
    binary, tail=code()
    windows=[]
    size=WIN*4
    setup(g,size)
    for start in range(0,VOCAB,WIN):
        end=min(start+WIN,VOCAB)
        y=x[start:end]
        tag=(TAG-np.arange(start,end,dtype="<u4")).tobytes()
        for q, stream in enumerate((y.tobytes(),tag)):
            loc=LOCAL+q*size
            ext=g.external(stream)
            for j in range(0,len(stream),65536):
                g.tma(q,ext+j,loc+j,min(len(stream)-j,65536))
        g.sync(3)
        g.vc(0,len(y)//512,LOCAL,12,5)
        g.sync(16)
        windows.append(winner(g,y,start,size))
    setup(g,256)
    for i,p in enumerate(windows):
        g.tma(0,p["score"],LOCAL+i*64,64)
        g.tma(1,p["tag"],LOCAL+256+i*64,64)
    g.sync(3)
    g.vc(tail,4,LOCAL,2)
    g.sync(16)
    final=winner(g,x,0,256)
    fixture(out,g.image(obj),binary,bytes(g.init),bytes(g.gold),g.counts,
            output_offset=RESULT,scope="four-window and global Top-1 from real Wave2 logits",
            windows=windows,top1=final,vocab=VOCAB,tie_probe=ties)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("table","scores","obj","out"):
        p.add_argument(n,type=Path)
    p.add_argument("--ties", action="store_true")
    a=p.parse_args()
    build(**vars(a))


if __name__=="__main__":
    main()
