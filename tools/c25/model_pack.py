"""Stream official Qwen checkpoints into the Gen2 software vpack candidate."""
import argparse
import json
import mmap
from pathlib import Path
import struct
import numpy as np

from tools import c11_qwen_export as small, c23_qwen15b as large
from tools.c11_qwen_export import Tensors, fp32
from tools.c12_smoothquant import Exporter
from tools.gen2_pack import FORMATS, pack, quantize


class Weights:
    def __init__(self, path, shape):
        spec = small if shape==5 else large
        if path.stat().st_size!=spec.MODEL_BYTES or spec.sha256(path)!=spec.MODEL_SHA256:
            raise ValueError("official checkpoint identity verification failed")
        with path.open("rb") as f:
            self.image=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
        self.tensors=Tensors(self.image)
    def weights(self,name,shape):
        return fp32(self.tensors.bf16("model."+name,shape))


class Writer(Exporter):
    def __init__(self, stream, group, fmt, symmetric=False, fit_affine=False):
        super().__init__(stream,group)
        self.fmt=fmt
        self.symmetric=symmetric
        self.fit_affine=fit_affine

    def matrix(self,name,weight,_bits,importance):
        rows,cols=weight.shape
        groups=cols//self.group
        # Candidate header format 3 retains G32 A8 with MXFP4 body and
        # native W4+zp (FP16 scales) only for the tied embedding/LM head.
        fmt = (1 if name == "embedding/lm_head" else 2) if self.fmt == 3 else self.fmt
        stride=self.group//2
        at=self.align()
        sn=2 if fmt==1 else 1
        scale=(at+rows*groups*stride+63)&~63
        zero=(scale+rows*groups*sn+63)&~63
        for start in range(0,rows,1024):
            chunk = weight[start:start+1024]
            if self.symmetric:
                # Symmetric signed INT4 from the C23 objective, carried on
                # the same asymmetric wire format with zero point fixed at 8.
                from tools.c23_quantize import calibrated_w4
                signed, q24 = calibrated_w4(chunk, importance)
                coded = (signed.astype(np.int16) + 8).astype(np.uint8)
                scales = np.maximum(q24.astype(np.float64)/2**24, 2**-24).astype("<f2")
                zp = np.full(scales.shape, 8, dtype=np.uint8)
            else:
                coded,scales,zp=quantize(chunk,importance,fmt,self.group,fit_affine=self.fit_affine)
            coded=pack(coded,4)
            for g in range(groups):
                pos=g*rows+start
                self.file.seek(at+pos*stride)
                self.file.write(coded[:,g].tobytes())
                self.file.seek(scale+pos*sn)
                self.file.write(scales[:,g].tobytes())
                if zp is not None:
                    self.file.seek(zero+pos)
                    self.file.write(zp[:,g].tobytes())
        end=(zero+rows*groups if fmt==1 else scale+rows*groups*sn)
        self.file.seek(end)
        self.parts[name]=dict(rows=rows,columns=cols,packed=at,scale=scale,
                              zero=zero if fmt==1 else None,end=end,group=self.group,
                              wire=FORMATS[fmt])


def create(source, calibration, output, shape, fmt, alpha=.6, symmetric=False, fit_affine=False):
    if not 0 <= alpha <= 1 or (symmetric and fmt != 1) or (fit_affine and (fmt == 2 or symmetric)):
        raise ValueError("invalid SmoothQuant alpha or zero-point mode")
    model=Weights(source,shape)
    with np.load(calibration) as f:
        stats=dict(f)
    stats["digest"]=large.sha256(calibration)
    if shape==15:
        layers,h,i,heads,dim,projects=large.LAYERS,large.H,large.I,large.HEADS,large.D,large.PROJECTS
    else:
        layers,h,i,heads,dim,projects=small.LAYERS,small.HIDDEN,small.INTER,small.HEADS,small.HEAD_DIM,small.PROJECTS
    ctx=2048
    group=64 if fmt==1 else 32
    partial=output.with_suffix(".part")
    with partial.open("wb") as stream:
        stream.write(struct.pack("<8s14I",b"VPKG2QW\0",1,group,layers,h,i,heads,2,dim,large.V,ctx,
                                 fmt,24,large.LUT,4295))
        writer=Writer(stream,group,fmt,symmetric,fit_affine)
        writer.matrix("embedding/lm_head",large.Bf16Rows(model.tensors.bf16("model.embed_tokens.weight",
                                                                           (large.V,h))),4,stats["m/head"])
        for idx in range(layers):
            prefix=f"layers.{idx}."
            weights={name:model.weights(prefix+name+".weight",(rows,cols)) for name,rows,cols,_ in projects}
            def shift(names):
                mag=np.maximum.reduce([np.max(np.abs(weights[n]),axis=0) for n in names])
                return large.smooth_scale(stats[f"p/{idx}.{names[0]}"],mag,alpha)
            att,ffn,down=shift(large.QKV),shift((large.GATE,large.UP)),shift((large.DOWN,))
            writer.q16(model.weights(prefix+"input_layernorm.weight",(h,))/att)
            writer.q16(model.weights(prefix+"post_attention_layernorm.weight",(h,))/ffn)
            factors={**dict.fromkeys(large.QKV,att),large.GATE:ffn,large.UP:ffn,large.DOWN:down}
            for name,rows,_,bias in projects:
                f=factors.get(name,1)
                weight=weights.pop(name)
                weight*=f
                if name==large.UP:
                    weight/=down[:,None]
                writer.matrix(f"{idx}.{name}",weight,4,stats[f"m/{idx}.{name}"]/np.square(f))
                if bias:
                    writer.q16(model.weights(prefix+name+".bias",(rows,)))
            print(f"{shape=} {fmt=} layer={idx+1}/{layers}",flush=True)
        writer.q16(model.weights("norm.weight",(h,)))
        freq=1e6**(-np.arange(0,dim,2,dtype=np.float64)/dim)
        angle=np.arange(ctx)[:,None]*freq
        writer.q16(np.stack((np.cos(angle),np.sin(angle)),axis=-1))
        writer.align()
        stream.write(np.rint(np.exp(-np.arange(large.LUT)/256)*(1<<24)).astype("<u4").tobytes())
        writer.align()
    partial.replace(output)
    report=dict(shape=shape,format=fmt,wire=None if fmt==3 else FORMATS[fmt],G=group,alpha=alpha,symmetric=symmetric,fit_affine=fit_affine,
                checkpoint_sha256=(large if shape==15 else small).MODEL_SHA256,
                calibration_sha256=stats["digest"],bytes=output.stat().st_size,sha256=large.sha256(output),
                panels="group-major compact K, expanded by gen2_pack.native_panels",
                account_context=ctx,kv_bytes=layers*ctx*4*(dim+4),
                matrices=writer.parts)
    output.with_suffix(".json").write_text(json.dumps(report,indent=2)+"\n")


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("source",type=Path)
    a.add_argument("calibration",type=Path)
    a.add_argument("output",type=Path)
    a.add_argument("--shape",type=int,choices=(5,15),required=True)
    a.add_argument("--fmt",type=int,choices=(1,2,3),required=True)
    a.add_argument("--alpha",type=float,default=.6)
    a.add_argument("--symmetric",action="store_true")
    a.add_argument("--fit-affine",action="store_true")
    p=a.parse_args()
    create(p.source,p.calibration,p.output,p.shape,p.fmt,p.alpha,p.symmetric,p.fit_affine)


if __name__=="__main__":
    main()
