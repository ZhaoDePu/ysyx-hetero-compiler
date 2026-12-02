"""Gen2 logical formats, Wave 1 wire encoding, and packed TC panel generation."""
import argparse
from pathlib import Path
import numpy as np

FORMATS = (0, 2, 3, 4, 5)
BITS = (8, 4, 4, 6, 2)
MX4 = np.array([0,1,2,3,4,6,8,12], dtype=np.int16)
MX6 = np.array([*range(16), *range(16,32,2), *range(32,64,4)], dtype=np.int16)


def pack(symbols, bits):
    data = np.asarray(symbols)
    if bits not in BITS or data.ndim == 0 or data.shape[-1]*bits % 8:
        raise ValueError("whole byte rows required")
    if np.any(data < 0) or np.any(data >= 1 << bits):
        raise ValueError("code out of range")
    data = data.astype(np.uint8, copy=False)
    if bits == 8:
        return data.copy()
    if bits == 4:
        return data[...,::2] | (data[...,1::2] << 4)
    if bits == 2:
        return data[...,::4] | (data[...,1::4]<<2) | (data[...,2::4]<<4) | (data[...,3::4]<<6)
    a,b,c,d = (data[...,i::4] for i in range(4))
    return np.stack((a | (b<<6), (b>>2) | (c<<4), (c>>4) | (d<<2)),axis=-1).reshape(
        *data.shape[:-1],data.shape[-1]*6//8)


def unpack(payload, bits):
    data = np.asarray(payload,dtype=np.uint8)
    if bits not in BITS or data.ndim == 0 or data.shape[-1]*8 % bits:
        raise ValueError("incomplete packed codes")
    if bits == 8:
        return data.copy()
    if bits == 6:
        a,b,c = (data[...,i::3] for i in range(3))
        code = (a&63, (a>>6)|((b&15)<<2), (b>>4)|((c&3)<<4), c>>2)
    else:
        code = tuple((data>>shift)&((1<<bits)-1) for shift in range(0,8,bits))
    return np.stack(code,axis=-1).reshape(*data.shape[:-1],data.shape[-1]*8//bits)


def decoded(code, fmt, zero=0):
    code = np.asarray(code,dtype=np.uint8)
    if not 0 <= fmt < len(FORMATS) or np.any(code >= 1 << BITS[fmt]):
        raise ValueError("invalid format or code")
    if fmt == 0:
        return code.view(np.int8)
    if fmt == 1:
        if np.any(np.asarray(zero)<0) or np.any(np.asarray(zero)>15):
            raise ValueError("W4 zero point outside four bits")
        return (code.astype(np.int16)-zero).astype(np.int8)
    if fmt in (2,3):
        book = MX4 if fmt==2 else MX6
        return (book[code & (len(book)-1)] * np.where(code<len(book),1,-1)).astype(np.int8)
    if np.any(code==3):
        raise ValueError("reserved ternary code")
    return np.array([0,1,-1],dtype=np.int8)[code]


def native_panels(codes, fmt, group, fold, m):
    """Return (G/(4F), F, 64) bytes, low bits first, per 16 output columns."""
    data = np.asarray(codes)
    if data.shape != (16,group) or fold not in (1,2) or not 0<m<=16//fold or group not in (32,64,128):
        raise ValueError("invalid TC panel geometry")
    if fmt in (2,3) and group!=32:
        raise ValueError("MX scales require G32")
    decoded(data,fmt)
    symbols = data.reshape(16,group//4,4).transpose(1,0,2).reshape(group//4,64)
    line = np.zeros((group//4,64),dtype=np.uint8)
    packed = pack(symbols,BITS[fmt])
    line[:,:packed.shape[-1]]=packed
    return line.reshape(group//(4*fold),fold,64)


def quantize(x, importance, fmt, group, fit_affine=False):
    """Return unsigned wire symbols and positive per-group scales."""
    w = np.asarray(x,dtype=np.float32).reshape(len(x),-1,group)
    diag = np.asarray(importance,dtype=np.float32).reshape(-1,group)
    if not np.isfinite(w).all() or not np.isfinite(diag).all() or np.any(diag<0):
        raise ValueError("non-finite weight or invalid importance")
    lo,hi = np.minimum(w.min(axis=-1),0),np.maximum(w.max(axis=-1),0)
    if fmt == 1:
        best = np.full_like(lo,np.inf)
        codes=np.zeros_like(w,dtype=np.uint8)
        scales=np.ones_like(lo,dtype="<f2")
        zeros=np.zeros_like(lo,dtype=np.uint8)
        def candidate(s, z):
            sf = s.astype(np.float32)
            q = np.rint(w/sf[...,None]+z[...,None]).clip(0,15)
            center = q-z[...,None]
            loss = np.sum(np.square(w-center*sf[...,None])*diag,axis=-1)
            improve = loss<best
            best[improve]=loss[improve]
            codes[improve]=q[improve].astype(np.uint8)
            scales[improve]=s[improve]
            zeros[improve]=z[improve]
            return center

        with np.errstate(under="ignore"):
            for rate in (1.,.95,.875,.8):
                s=np.maximum((hi-lo)*(rate/15),2**-24).astype("<f2")
                z=np.rint(-lo*rate/s.astype(np.float32)).clip(0,15).astype(np.uint8)
                center = candidate(s,z)
                if fit_affine:
                    # Keep the original candidate. Refit on the diagonal
                    # objective using actual representable FP16 step sizes.
                    for zdelta in (-1,0,1):
                        zp = (z.astype(np.int16)+zdelta).clip(0,15).astype(np.uint8)
                        c = candidate(s,zp) if zdelta else center
                        denom = np.sum(c*c*diag,axis=-1)
                        numer = np.sum((w*c)*diag,axis=-1)
                        ls = np.divide(numer,denom,out=s.astype(np.float32),where=denom>0)
                        candidate(np.maximum(ls,2**-24).astype("<f2"),zp)
        return codes,scales,zeros
    if fmt in (2,3):
        book=(MX4 if fmt==2 else MX6).astype(np.float32)/(2 if fmt==2 else 8)
        mid=(book[:-1]+book[1:])*.5
        magnitude=np.abs(w)
        e=np.floor(np.log2(np.maximum(magnitude.max(axis=-1)/book[-1],2.**-126)))
        best=np.full_like(lo,np.inf)
        codes=np.zeros_like(w,dtype=np.uint8)
        scale=np.zeros_like(lo,dtype=np.uint8)
        for delta in (-1,0,1,2):
            exponent=(e+delta).clip(-126,127).astype(np.int16)
            unit=np.exp2(exponent.astype(np.float32))
            idx=np.searchsorted(mid,magnitude/unit[...,None])
            loss=np.sum(np.square(magnitude-book[idx]*unit[...,None])*diag,axis=-1)
            mask=loss<best
            best[mask]=loss[mask]
            scale[mask]=(exponent[mask]+127).astype(np.uint8)
            codes[mask]=(idx[mask]+np.where(w[mask]<0,len(book),0)).astype(np.uint8)
        return codes, scale, None
    if fmt==0 and group==x.shape[-1]:
        scale=np.maximum(np.maximum(hi,-lo)/127,2**-24).astype("<f2")
        return np.rint(w/scale.astype(np.float32)[...,None]).clip(-127,127).astype(np.int8).view(np.uint8),scale,None
    if fmt==4 and group==x.shape[-1]:
        peak=np.max(np.abs(w),axis=-1,keepdims=True)
        mask=np.abs(w)>peak/3
        scale=np.maximum((np.abs(w)*mask).sum(axis=-1)/np.maximum(1,mask.sum(axis=-1)),
                         2**-24).astype("<f2")
        return np.where(mask,np.where(w>0,1,2),0).astype(np.uint8),scale,None
    raise ValueError("incompatible format/group; E3M2 has no Wave 1 wire mode")


def e3m2_to_int8(symbols,e8m0):
    """Lossless G32 import into wire INT8+E8M0, when its dynamic range fits."""
    code=np.asarray(symbols)
    e=np.asarray(e8m0)
    if code.shape[-1:]!=(32,) or np.any(code<0) or np.any(code>63) or np.any(e<0) or np.any(e>254):
        raise ValueError("invalid E3M2 group or scale")
    if e.shape!=code.shape[:-1]:
        raise ValueError("expected one scale per G32 group")
    code=code.astype(np.int16)
    ex=(code>>2)&7
    f=code&3
    unit=np.where(ex==0,f,(4+f)<<np.maximum(ex-1,0))
    unit=np.where(code&32,-unit,unit)
    shift=np.full(e.shape,-1,dtype=np.int16)
    result=np.zeros_like(unit)
    for n in range(5):
        candidate=unit>>n
        exp=e.astype(np.int16)+n-4
        eligible=(shift<0)&(exp>=0)&(exp<=254)&np.all((unit&((1<<n)-1))==0,axis=-1)
        eligible &= np.all((candidate>=-128)&(candidate<=127),axis=-1)
        result[eligible]=candidate[eligible]
        shift[eligible]=n
    if np.any(shift<0):
        raise ValueError("E3M2 group cannot be represented as INT8 with one E8M0 scale")
    exp=e.astype(np.int16)+shift-4
    return result.astype(np.int8),exp.astype(np.uint8)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path,help="numpy file of unsigned codes [16, G]")
    p.add_argument("output",type=Path)
    p.add_argument("--fmt",type=int,required=True,choices=range(5))
    p.add_argument("--group",type=int,required=True,choices=(32,64,128))
    p.add_argument("--fold",type=int,default=1)
    p.add_argument("--m",type=int,default=1)
    args=p.parse_args()
    args.output.write_bytes(native_panels(np.load(args.input,allow_pickle=False),args.fmt,args.group,
                                         args.fold,args.m).tobytes())


if __name__ == "__main__":
    main()
