"""Compare finite vocabulary logits with exact binary32 ULP bins."""
import numpy as np

ULP_BOUNDS=(0,1,2,4,8,16,32,64,128,256,1024,2147483647,4294967295)


def compare_logits(left, right):
    left,right=(np.ascontiguousarray(x,dtype="<f4") for x in (left,right))
    if left.shape!=right.shape or np.any(np.isnan(left)|np.isnan(right)):
        raise ValueError("invalid logits")
    present=np.isfinite(left)&np.isfinite(right)
    if not np.array_equal(left[~present],right[~present]):
        raise ValueError("nonfinite logits disagree")
    left,right=left[present],right[present]
    if not left.size:
        raise ValueError("no finite logits")
    x,y=(v.astype(np.float64) for v in (left,right))
    def key(v):
        w=v.view("<u4").astype(np.int64)
        return np.where(w>=1<<31, (1<<31)-(w&0x7fffffff), w+(1<<31))
    d=np.abs(key(left)-key(right))
    n=np.bincount(np.searchsorted(ULP_BOUNDS,d),minlength=len(ULP_BOUNDS))
    scale=np.linalg.norm(x)*np.linalg.norm(y)
    cosine=float(np.clip(x@y/scale,-1,1)) if scale else float(np.array_equal(x,y))
    return dict(elements=int(x.size), cosine=cosine,
                max_abs=float(np.max(np.abs(x-y))),max_ulp=int(d.max()),
                exact_bits=int(np.count_nonzero(left.view("<u4")==right.view("<u4"))),
                ulp_bins={str(k):int(v) for k,v in zip(ULP_BOUNDS,n,strict=True)})
