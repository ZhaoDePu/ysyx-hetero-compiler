"""Exercise signed GQA with an absolute RoPE position and one history record."""
import argparse
import ctypes
from pathlib import Path

import numpy as np
from tempfile import TemporaryDirectory

from tools.c32.model import AuditedDense, Wave2
from tools.c48a.rtl_vectors import quant
from tools.c48b.repair_probe import update
from tools.c48c.repair_rtl import write_case


def write_at_position(a, mode, pos, history, emb, hidden, a8, old, record):
    parent = a.out / mode
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent) as tmp:
        # The C48C fixture derives the K extent from pos. Bind with its
        # compact extent first and then set the independent MMIO position.
        extent = history + 1
        write_case(argparse.Namespace(**(vars(a) | {"out":Path(tmp)})),
                   "repair", extent, emb, hidden, a8, old, record)
        fixture = Path(tmp) / (f"repair-pos{extent}" if extent < 2047 else "repair-tail")
        setup = fixture / "case.hex"
        words = setup.read_text().splitlines()
        words[5] = f"{pos:08x}"
        setup.write_text("\n".join(words)+"\n")
        ranges = fixture / "write-ranges.hex"
        row = ranges.read_text()
        addr = int(row[:16], 16) + (pos-extent)*1088
        ranges.write_text(f"{addr:016x}"+row[16:])
        fixture.rename(parent / f"repair-pos{pos}")



if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","weights","lib","vectors","images","out","tcm"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--high",action="store_true")
    a=p.parse_args()
    h=np.fromfile(a.vectors/"pos-1.hidden.f32","<f4")
    m=Wave2(AuditedDense(a.source,a.weights,a.lib/"native.so"),a.lib/"wave.so")
    token=198
    emb=m.w.embed(token)
    q=quant(np.concatenate((m.norm("mtp.pre_fc_norm_embedding",emb),
                           m.norm("mtp.pre_fc_norm_hidden",h))),
            ctypes.CDLL(str(a.lib/"gen3.so")))
    sample=(a.vectors/"pos-1.kv8").read_bytes()
    for pos in (0,15,318,1138,2047):
        for name,history in (("short",int(pos>0)),("full",max(0,pos-1))):
            native,_=update(m,token,h,pos)
            write_at_position(a,name,pos,history,emb,h,q,sample*history,native)
