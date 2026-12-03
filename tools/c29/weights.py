"""Build real C29 INT8/G128 and frozen-native 32-column weight images."""
import argparse
import json
from pathlib import Path
import mmap
import struct

import numpy as np

from tools.c11_qwen_export import fp32, sha256
from tools.c26.checkpoint import assets


def align(n,unit=64):
    return (n+unit-1)//unit*unit


def header(cfg,fmt,g,ctx=2048):
    return struct.pack("<8s14I",b"VPKG2QW\0",1,g,cfg["num_hidden_layers"],cfg["hidden_size"],
                       cfg["intermediate_size"],cfg["num_attention_heads"],cfg["num_key_value_heads"],
                       cfg["head_dim"],cfg["vocab_size"],ctx,fmt,24,4097,4295)


def extend(out,length):
    seek=out.tell()
    if length<seek:
        raise ValueError("output overlap")
    out.write(bytes(length-seek))


def build_i8(source,sample,new):
    cfg,index,files=assets(source)
    old=json.loads(sample.with_suffix(".json").read_bytes())
    matrices,extras={},{}
    new.parent.mkdir(parents=True,exist_ok=True)
    with new.with_suffix(".part").open("w+b") as out,sample.open("rb") as ref:
        out.write(header(cfg,0,128))
        for name,m in old["matrices"].items():
            n,k=m["rows"],m["columns"]
            if not k or k%128:
                raise ValueError(f"{name}: UINT8 group-major geometry")
            group=128
            rows_per_group=k//group
            matrix=files[index[name]].bf16(name,(n,k))
            packed=align(out.tell())
            scales=align(packed+n*k)
            end=scales+2*n*rows_per_group
            for lo in range(0,n,256):
                row=fp32(matrix[lo:lo+256]).reshape(-1,rows_per_group,group)
                peak=np.max(np.abs(row),axis=-1)
                scale=np.maximum(peak/127,2**-24).astype("<f2")
                codes=np.rint(row/scale.astype(np.float32)[:,:,None]).clip(-127,127).astype(np.int8)
                for g in range(rows_per_group):
                    at=g*n+lo
                    out.seek(packed+at*group)
                    out.write(codes[:,g].tobytes())
                    out.seek(scales+2*at)
                    out.write(scale[:,g].tobytes())
            out.seek(end)
            matrices[name]=dict(rows=n,columns=k,packed=packed,scale=scales,zero=None,end=end,group=group,wire=0)
        for name,m in old["extras"].items():
            start=align(out.tell())
            extend(out,start)
            ref.seek(m["offset"])
            n=m["end"]-m["offset"]
            out.write(ref.read(n))
            extras[name]=dict(offset=start,shape=m["shape"],end=out.tell())
        extend(out,align(out.tell()))
    new.with_suffix(".part").replace(new)
    payload={kind:sum(m["end"]-m["packed"] for n,m in matrices.items() if n.startswith(prefix))
             +sum(m["end"]-m["offset"] for n,m in extras.items() if n.startswith(prefix))
             for kind,prefix in (("text","model.language_model."),("mtp","mtp."))}
    meta=dict(format=0,group=128,bytes=new.stat().st_size,sha256=sha256(new),matrices=matrices,
              extras=extras,payload=payload,policy="symmetric INT8 RNE from BF16; FP16 positive scale")
    new.with_suffix(".json").write_text(json.dumps(meta,indent=2)+"\n")


def native_chunk(codes,scale,zero,n,g,dense=False):
    # Logical rows are consecutive output channels, sliced into 2x16.
    groups,rows,step=codes.shape
    bits=step*8//g
    if bits not in (4,8) or rows>n or n%32:
        raise ValueError("invalid native B chunk")
    half=4 if bits==8 else 2
    expanded=np.zeros((groups,n,step),dtype=np.uint8)
    expanded[:,:rows]=codes
    planes=expanded.reshape(groups,n//32,2,16,g//4,half).transpose(1,0,2,4,3,5)
    if dense and bits!=4:
        raise ValueError("dense_b4 accepts four-bit codes only")
    line=32 if dense else 64
    block=native_b_bytes=2*(g//4)*line
    output=np.zeros((n//32,groups,block+128),dtype=np.uint8)
    output[:,:,:block].reshape(n//32,groups,2,g//4,line)[...,:16*half]=planes.reshape(
        n//32,groups,2,g//4,16*half)
    sf=np.zeros((groups,n),dtype="<u2")
    sf[:,:rows]=scale
    output[:,:,block+64:block+128]=sf.reshape(groups,n//32,32).transpose(1,0,2).copy().view(np.uint8)
    if zero is not None:
        zp=np.zeros((groups,n),dtype=np.uint8)
        zp[:,:rows]=zero
        pairs=zp[:,::2]|(zp[:,1::2]<<4)
        output[:,:,block:block+16]=pairs.reshape(groups,n//32,16).transpose(1,0,2)
    return output,native_b_bytes


def native_image(compact,out,ctx,dense=False):
    old=json.loads(compact.with_suffix(".json").read_bytes())
    if old["format"] not in (0,1):
        raise ValueError("freeze-native image emits INT8/W4+zp")
    weights={}
    extras={}
    with compact.open("rb") as source,out.with_suffix(".part").open("wb") as f:
        mm=mmap.mmap(source.fileno(),0,access=mmap.ACCESS_READ)
        f.write(b"C29D4\0\0\1" if dense else b"C29NAT\0\1")
        for name,m in old["matrices"].items():
            n,k,g=m["rows"],m["columns"],m["group"]
            groups=k//g
            stride=g if old["format"]==0 else g//2
            code=np.ndarray((groups,n,stride),"u1",mm,m["packed"])
            scales=np.ndarray((groups,n),"<u2",mm,m["scale"])
            zeros=np.ndarray((groups,n),"u1",mm,m["zero"]) if m["zero"] is not None else None
            first=align(f.tell(),4096)
            extend(f,first)
            for lo in range(0,n,2048):
                hi=min(lo+2048,n)
                buf,bbytes=native_chunk(code[:,lo:hi],scales[:,lo:hi],
                                        zeros[:,lo:hi] if zeros is not None else None,align(hi-lo,32),g,dense)
                f.write(buf.tobytes())
            del code,scales,zeros
            weights[name]=dict(rows=n,cols=k,group=g,wire=m["wire"],block_channels=32,begin=first,end=f.tell(),
                               bytes_per_block=bbytes+128,plane0=0,plane1=bbytes//2,
                               zero_book=bbytes,weight_scale=bbytes+64)
        for name,m in old["extras"].items():
            first=align(f.tell())
            extend(f,first)
            f.write(mm[m["offset"]:m["end"]])
            extras[name]=dict(offset=first,end=f.tell(),shape=m["shape"])
        extend(f,align(f.tell(),4096))
        mm.close()
    out.with_suffix(".part").replace(out)
    state=18*(16*128*128*4+6144*3*4)
    layout={}
    cursor=out.stat().st_size
    for name,size in (("target_DN_conv_pages",2*state),("target_KV8",6*(ctx+2)*1088),
                      ("draft_KV8",(ctx+2)*1088),("work_pool",128*2**20),("guard",4096)):
        z=align(cursor,4096); layout[name]=[z,z+size]; cursor=z+size
    limit=int((1.24 if dense else 1.)*2**30)
    meta=dict(dense_b4=dense,format=old["format"],bytes=out.stat().st_size,sha256=sha256(out),source_sha256=old["sha256"],
              geometry="tile-major, group-minor, two native B lanes then zero/book and scale lines",
              model_matrices=weights,extras=extras,context=ctx,peak_bytes=cursor,regions=layout,pool_bytes=limit,
              fits=cursor<=limit,format_scope="proposed dense_b4 or frozen native scale data; model scheduling separate")
    out.with_suffix(".json").write_text(json.dumps(meta,indent=2)+"\n")
    if not meta["fits"]:
        raise ValueError("image plus state exceeds chosen qualification pool")
    print(f"C29_NATIVE_PACK_PASS format={old['format']} image_bytes={meta['bytes']} peak_bytes={cursor}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="task",required=True)
    x=sub.add_parser("i8")
    for k in ("source","sample","out"):
        x.add_argument(k,type=Path)
    x=sub.add_parser("native")
    x.add_argument("compact",type=Path)
    x.add_argument("out",type=Path)
    x.add_argument("--context",type=int,default=2048)
    x.add_argument("--dense-b4",action="store_true")
    a=p.parse_args()
    if a.task=="i8":
        build_i8(a.source,a.sample,a.out)
    else:
        native_image(a.compact,a.out,a.context,a.dense_b4)


if __name__=="__main__":
    main()
