"""Prove the clean-term SC precondition for the official 2B L0 QKV scales."""
import argparse
import json
from pathlib import Path

import numpy as np

from tools.c29.sc_vectors import QKV


def inspect(c26,fmt):
    ref=c26/"models"/"2B"/f"f{fmt}.vpack"
    mat=json.loads(ref.with_suffix(".json").read_text())["matrices"][QKV]
    g,rows,cols=(mat[i] for i in ("group","rows","columns"))
    n=rows*(cols//g)
    s=np.memmap(ref,dtype="<f2" if fmt==1 else "u1",mode="r",offset=mat["scale"],shape=(n,))
    if fmt==1:
        if not (np.isfinite(s).all() and np.all(s>=0)):
            raise ValueError("outside positive finite FP16 weight-scale domain")
        max_weight_scale=float(s.max())
    else:
        if np.any(s==255):
            raise ValueError("reserved MXFP4 scale exponent")
        max_weight_scale=float(2.0**(int(s.max())-127))
    _,exponent=np.frexp(max_weight_scale)
    ceiling=float(2.0**int(exponent))
    # int32 Q16 activation magnitude <= 2^31. The positive dynamic scale
    # divider 127 keeps its real FP16 output below 259 after rounding.
    # Use 512 and an extra factor of two for mantissa normalization.
    # Ignoring MXFP4's final division by two further overbounds its seed.
    coeff=15 if fmt==1 else 12
    dot_bound=g*128*coeff
    term_bound=int(dot_bound*512*ceiling*65536*2)+1
    if term_bound>=(1<<47):
        raise ValueError("SC job requires missing overflow metadata or CPU recompute")
    return dict(fmt=fmt,rows=rows,group=g,scale_count=n,upper_weight_scale=ceiling,
                max_model_weight_scale=max_weight_scale,int32_activation_q16_guard=1<<31,
                activation_fp16_ceiling=512,abs_dot_bound=dot_bound,
                conservative_abs_s48_term_bound=term_bound,s48_clip_limit=1<<47)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("c26",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    values=[inspect(a.c26,i) for i in (1,2)]
    a.out.write_text(json.dumps(values,indent=2)+"\n")
    print(json.dumps(values,indent=2))


if __name__=="__main__":
    main()
