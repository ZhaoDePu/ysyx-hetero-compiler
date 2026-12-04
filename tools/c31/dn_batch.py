
"""Build a real 0.8B L0 FP32 DN 32-row state batch into one NPC START."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from firmware.gen2_npc.build import link_text
from tools.c27.waits import Access
from tools.c28.plan import DEFAULT_DDR, Layout, Plan
from tools.c31.layers import ROOT, macro
from tools.vc_asm import assemble

BASE=0x1c0000
NROWS=32
ROW=512
SLOT=ROW*NROWS
OUT=0x1000000


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def prepare(activation,oracle,npc,dst):
    with np.load(activation) as z:
        age=z["state_before"][0,:NROWS,:].astype("<f4")
        prediction=z["value"][0,:NROWS].astype("<f4")
        k=z["key"][0].astype("<f4")
        q=z["query"][0].astype("<f4")
        alpha=z["alpha"][0].astype("<f4")
        beta=z["beta"][0].astype("<f4")
        model_after=z["state_after"][0,:NROWS,:].astype("<f4")
        model_score=z["dn"][0,:NROWS].astype("<f4")
    vc=ct.CDLL(str(oracle)).c26_dn
    p=ct.c_void_p
    vc.argtypes=[p,p,p,ct.c_uint32,ct.c_uint32,ct.c_uint32,p]
    vc.restype=None
    src=bytearray(8*SLOT)
    expected=bytearray(2*SLOT)
    state_diff=out_diff=0
    for row in range(NROWS):
        data=(alpha.tobytes(),beta.tobytes(),prediction[row].tobytes(),
              k.tobytes(),q.tobytes(),bytes(64),bytes(ROW),age[row].tobytes())
        for slot,v in enumerate(data):
            at=slot*SLOT+row*ROW
            src[at:at+len(v)]=v
        current=age[row].copy()
        val=np.zeros(1,"<f4")
        vc(current.ctypes.data,k.ctypes.data,q.ctypes.data,alpha.view("<u4"),beta.view("<u4"),
           prediction[row].view("<u4"),val.ctypes.data)
        state_diff+=int(np.count_nonzero(current.view("<u4")!=model_after[row].view("<u4")))
        out_diff+=int(val.view("<u4")[0]!=model_score[row].view("<u4"))
        expected[row*ROW:row*ROW+4]=val.tobytes()
        expected[SLOT+row*ROW:SLOT+(row+1)*ROW]=current.tobytes()

    routines=ROOT/"firmware/gen2_npc/vc_wave2b.vcs"
    prelude="LOOP 1\nLOOP 8\nLOAD v0 7\nROWSTORE v0 0 0\nAGAIN\nAGAIN\n"
    bodies=["\n".join(macro(routines,r).splitlines()[1:-1]) for r in ("dn","flush")]
    vc_bin,_=assemble("@DN_ROW\n"+prelude+"\n".join(bodies)+"\nEND\n")
    plan=Plan(Layout.load(),DEFAULT_DDR,0x1010000)
    plan.tma("inputs_alpha_beta_v_k",0,0,BASE,4*SLOT)
    plan.tma("inputs_q_and_clear_scores",1,4*SLOT,BASE+4*SLOT,2*SLOT)
    plan.tma("read_committed_state_16KiB",0,7*SLOT,BASE+7*SLOT,SLOT)
    for row in range(NROWS):
        at=BASE+row*ROW
        d=1<<9 | 0xffff<<18 | at<<34 | 8<<56 | 3<<60
        accesses=tuple(Access("sram",at+slot*SLOT,ROW if slot in (3,4,6,7) else 64,
                              slot in (5,6)) for slot in range(8))
        plan.add(f"dn_row_{row}",4,d,accesses)
    plan.tma("write_scores_and_shadow_state",2,OUT,BASE+5*SLOT,2*SLOT)
    code=link_text(npc)
    binary,queues=plan.emit(code)
    manifest=dict(output_offset=OUT,ddr_base=DEFAULT_DDR,ddr_input_bytes=len(src),
                  ld0=2,ld1=1,st=1,tc=0,vc=NROWS,sc=0,net=0,
                  tcm_bytes=len(binary),code_bytes=len(code),vc_bytes=len(vc_bin),
                  state_payload_bytes=SLOT,rows=NROWS,head=0,starts=1,
                  provenance="Qwen3.5-0.8B W4+zp Layer 0 second prompt token",
                  source_activation_sha256=digest(activation.read_bytes()),output_sha256=digest(expected),
                  golden="independent frozen Wave2 C99 oracle using real C26 pre-DN activation and state",
                  against_original_model_cpu=dict(state_mismatch_elements=state_diff,
                                                  score_mismatch_elements=out_diff),queues=queues)
    dst.mkdir(parents=True,exist_ok=False)
    for name,blob in (("npc.bin",binary),("vc.bin",vc_bin),("ddr_init.bin",src),
                      ("ddr_expected.bin",expected),("mailbox_expected.bin",b"")):
        (dst/name).write_bytes(blob)
    (dst/"case.json").write_text(json.dumps(manifest,indent=2)+"\n")
    (dst/"schedule.json").write_text(json.dumps(plan.describe(),indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("activation","oracle","npc","out"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    prepare(a.activation,a.oracle,a.npc,a.out)


if __name__=="__main__":
    main()
