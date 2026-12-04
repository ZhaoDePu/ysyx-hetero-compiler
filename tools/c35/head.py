"""Project real tied weights and reduce the resulting C31L vocabulary windows."""
import argparse
import ctypes as ct
from pathlib import Path
import struct

import numpy as np

from tools.c30.schedule import tc, transfer
from tools.c31.layer_table import HEADER, MATRIX, WINDOW
from tools.c32.cast import FAST_MAX, FAST_MIN, program as cast
from tools.c32.g64_tile import CFG, TC_OUT, WEIGHT
from tools.c33.ffn_graph import LIVE
from tools.c33.quant import Layout, program as g64
from tools.c33.quant_case import DDR, QUANT, fixture
from tools.c34.top1 import TAG, code as reduction, setup, winner
from tools.c35.records import ReplayGraph


def reduction_base(groups):
    """Place the vocabulary scan clear of the live A panel and per-group config."""
    base, slot = 0x18000, WINDOW*4
    panel_end = QUANT+2*Layout(groups).slot_bytes
    config_end = CFG+groups*192
    scratch = [(base,base+2*slot)]+[(base+i*slot,base+i*slot+64) for i in range(2,8)]
    if (base < panel_end or scratch[-1][1] > 2<<20
            or any(lo < config_end and CFG < hi for lo,hi in scratch)):
        raise ValueError("vocabulary reduction overlaps live projection operands")
    return base


def geometry(blob):
    fields = HEADER.unpack_from(blob)
    magic, ver, layers, _, mat, aux, windows, hidden, _, vocab, _, nm, _, head, *_ = fields
    if (((magic, ver, layers, vocab) != (b"C31L", 1, 25, 248320))
            or not (0 <= head < nm and mat+nm*MATRIX.size == aux <= windows)
            or len(blob) != windows+32):
        raise ValueError("invalid C31L tied-head directory")
    offset, size, n, k, group, fmt = MATRIX.unpack_from(blob, mat+head*MATRIX.size)
    pitch = k//64*1152
    if (n,k,group,fmt) != (vocab,hidden,64,2) or size != n//32*pitch or offset%4096:
        raise ValueError("inconsistent native tied weight geometry")
    spans = tuple(struct.iter_unpack("<II", blob[windows:]))
    if spans != tuple((i,min(i+WINDOW,vocab)) for i in range(0,vocab,WINDOW)):
        raise ValueError("invalid contiguous four-window reduction")
    return offset, size, k, pitch, spans


def project_window(g, prefix, x, a, start, pitch, lo, hi, cast_fast, cast_wide):
    """Emit a complete 16-bit vocabulary window and return its live DDR view."""
    groups = len(x)//64
    jobs = tc("tied head", 1, 64, groups,
              dict(weight=[WEIGHT,WEIGHT+pitch], configuration=[CFG,CFG+groups*192],
                   b0_stride_lines=18,b1_stride_lines=18), TC_OUT).descriptor
    jobs = jobs & ~(((1 << 22)-1)<<22) | a<<22
    raw = np.empty(hi-lo, "<i4")
    window_offset = lo//32*pitch
    view = prefix[start+window_offset:start+hi//32*pitch]
    g.raw(ct.create_string_buffer(view),hi-lo,len(x),64,x.ctypes.data,raw.ctypes.data)
    y = raw.astype("<f4") * np.float32(2**-16)
    g.mail.extend(raw[::32].tobytes())
    logits = g.output(y.tobytes())
    for tile in range(0,(hi-lo)//32,252):
        count = min(252,(hi-lo)//32-tile)
        ext = DDR+window_offset+tile*pitch
        ld0 = transfer("native weight",0,ext,WEIGHT,pitch).descriptor
        ld1 = transfer("native metadata",1,ext+1024,CFG,128,groups,1152,192).descriptor
        g.stepped(count,pitch,ld0,ld1,3,jobs)
        block = raw[tile*32:(tile+count)*32]
        in_range = int(block.min()) >= FAST_MIN and int(block.max()) <= FAST_MAX
        if not in_range and cast_wide is None:
            raise ValueError("tied-head output needs the full-range cast")
        entry = cast_fast if in_range else cast_wide
        g.vc(entry,count,TC_OUT,10,2)
        g.vc(entry,count,TC_OUT+64,10,2)
        g.sync(16)
        g.tma(2,logits+tile*128,TC_OUT,128,count,128,256)
        g.sync(4)
    return y, logits


def build(table, weights, vector, library, obj, out, windows):
    directory = table.read_bytes()
    start, _, hidden, pitch, spans = geometry(directory)
    spans = spans[:windows]
    x = np.ascontiguousarray(np.load(vector,allow_pickle=False), "<f4")
    if x.shape != (hidden,):
        raise ValueError("wrong input-activation width")
    lib = ct.CDLL(str(library))
    project = lib.c32_native_w4_raw
    project.argtypes = [ct.c_void_p,ct.c_uint,ct.c_uint,ct.c_uint,ct.c_void_p,ct.c_void_p]
    project.restype = None
    groups = hidden//64
    end = start+spans[-1][1]//32*pitch
    result = (end+8*1024*1024+4095)//4096*4096
    g = ReplayGraph(project,result)
    with weights.open("rb") as stream:
        prefix = stream.read(end)
    if len(prefix) != end or g.external(prefix) != 0:
        raise ValueError("truncated native weight image or unexpected load address")
    quant = g64()
    fast = cast("fast")[0]
    all_cast = cast("wide")[0]
    top, merge = reduction()
    vc_entry = (len(quant)+len(fast)+len(all_cast))//4
    source = g.external(x.tobytes())
    g.tma(0,source,LIVE,x.nbytes)
    g.sync(1)
    a = g.quant(x,LIVE,0)
    candidates, all_logits = [], []
    slot = WINDOW*4
    base = reduction_base(groups)
    setup(g,slot,base)
    for lo, hi in spans:
        y,logits = project_window(g,prefix,x,a,start,pitch,lo,hi,
                                  len(quant)//4,(len(quant)+len(fast))//4)
        all_logits.append(y)
        tags = (TAG-np.arange(lo,hi,dtype="<u4")).tobytes()
        ids = g.external(tags)
        for i in range(0,len(tags),65536):
            count=min(65536,len(tags)-i)
            g.tma(0,logits+i,base+i,count)
            g.tma(1,ids+i,base+slot+i,count)
        g.sync(3)
        g.vc(vc_entry,len(y)//512,base,12,5)
        g.sync(16)
        candidates.append(winner(g,y,lo,slot,base))
    setup(g,256,base)
    for i,item in enumerate(candidates):
        g.tma(0,item["score"],base+i*64,64)
        g.tma(1,item["tag"],base+256+i*64,64)
    g.sync(3)
    g.vc(vc_entry+merge,len(candidates),base,2)
    g.sync(16)
    final = winner(g,np.concatenate(all_logits),0,256,base)
    fixture(out,g.image(obj,directory),quant+fast+all_cast+top,bytes(g.init),bytes(g.gold),
            g.counts,output_offset=result,mailbox=bytes(g.mail),vocab=sum(hi-lo for lo,hi in spans),
            scope="real tied LM Head projection and live VC Top-1 from genuine normalized hidden",
            candidates=candidates,top1=final,parameter_bytes=len(directory),
            runtime_c31l_head_offset=True,weight_bytes=end-start)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("table","weights","vector","library","obj","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--windows",type=int,choices=(1,4),default=4)
    build(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
