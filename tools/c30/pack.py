"""Direct Gen2.1 dense-B4 image and projection arena layout from C26 vpack."""
import argparse
import json
import mmap
from pathlib import Path

import numpy as np

from tools.c11_qwen_export import sha256
from tools.c29.weights import align

BASE=0x800000000
WORK=64*2**20
GUARD=4096
MATS=("0.8B","2B")
POOLS={"0.8B":int(.65*2**30),"2B":int(1.25*2**30)}


def layout(groups,g,bank):
    if not 1<=groups<=1024 or g not in (32,64) or bank not in (1,2):
        raise ValueError("dense tile geometry")
    start=bank<<19
    stride=16*g+128
    weight=[start,start+groups*stride]
    # Two static config lines come from each dense record. A third line
    # carries per-token activation scale and can be filled by a strided DMA.
    cfg=[weight[1],weight[1]+groups*192]
    act=[cfg[1],cfg[1]+groups*g*8]
    output=[act[1],act[1]+128]
    if output[-1]>start+0x40000:
        raise ValueError("whole K-chain and output exceed reserved bank region")
    return dict(weight=weight,configuration=cfg,activation=act,output_s32=output,
                b0_stride_lines=stride//64,b1_stride_lines=stride//64,
                cfg_stride_lines=3,a_stride_lines=g//8,sram_base=start,b1_offset=g*8)


def record_chunk(codes,scales,zeros,g):
    # Input rows are original group-major 4-bit codes. Blocks carry two
    # independent 16-column lanes and compact consecutive K4 half-lines.
    ng,n,_=codes.shape
    npad=align(n,32)
    blocks=npad//32
    raw=np.zeros((ng,npad,g//2),np.uint8)
    raw[:,:n]=codes
    b=raw.reshape(ng,blocks,2,16,g//4,2).transpose(1,0,2,4,3,5)
    body=g*16
    output=np.zeros((blocks,ng,body+128),np.uint8)
    output[:,:,:body]=b.reshape(blocks,ng,body)
    f=np.zeros((ng,npad),"<u2")
    f[:,:n]=scales
    output[:,:,body+64:]=f.reshape(ng,blocks,32).transpose(1,0,2).copy().view(np.uint8)
    if zeros is not None:
        z=np.zeros((ng,npad),np.uint8)
        z[:,:n]=zeros
        output[:,:,body:body+16]=(z[:,::2]|(z[:,1::2]<<4)).reshape(ng,blocks,16).transpose(1,0,2)
    return output


def pool(size,bytes_,ctx):
    if size not in MATS or ctx not in (128,2048):
        raise ValueError("pool applicability")
    dn_conv=18*(16*128*128*4+6144*3*4)
    # Six target attention layers and the single MTP draft share this stride.
    arena=(("dense_all_weights",bytes_),("dn_conv_committed",dn_conv),("dn_conv_shadow",dn_conv),
           ("target_kv8",6*(ctx+2)*1088),("draft_kv8",(ctx+2)*1088),
           ("work",WORK),("guard",GUARD))
    tail=0
    spans={}
    for k,n in arena:
        start=align(tail,4096);tail=start+n
        spans[k]=[start,tail]
    if tail>POOLS[size]:
        raise ValueError(f"{size} dense DDR peak {tail} exceeds {POOLS[size]}")
    return dict(context=ctx,peak_bytes=tail,cap_bytes=POOLS[size],margin_bytes=POOLS[size]-tail,spans=spans)


def build(size,fmt,src,out):
    p=src/f"f{fmt}.vpack"
    old=json.loads(p.with_suffix(".json").read_bytes())
    if old["format"]!=fmt or fmt not in (1,2) or old["sha256"]!=sha256(p):
        raise ValueError("C26 source image identity")
    out.parent.mkdir(parents=True,exist_ok=True)
    ms={};aux={}
    with p.open("rb") as f,out.with_suffix(".part").open("wb") as target:
        image=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
        target.write(b"C30G21B\x01")
        for name,m in old["matrices"].items():
            n,k,g=m["rows"],m["columns"],m["group"]
            if (fmt,g) not in ((1,64),(2,32)) or k%g:
                raise ValueError("unsupported pack matrix")
            ng=k//g
            base=align(target.tell(),4096)
            target.write(bytes(base-target.tell()))
            code=np.ndarray((ng,n,g//2),"u1",image,m["packed"])
            factor=np.ndarray((ng,n),"<u2" if fmt==1 else "u1",image,m["scale"])
            zero=np.ndarray((ng,n),"u1",image,m["zero"]) if fmt==1 else None
            for lo in range(0,n,2048):
                hi=min(lo+2048,n)
                arr=record_chunk(code[:,lo:hi],factor[:,lo:hi],zero[:,lo:hi] if zero is not None else None,g)
                target.write(arr.tobytes())
            del code,factor,zero
            extent=target.tell()-base
            payload=align(n,32)//32*ng*(g*16+128)
            if extent!=payload:
                raise ValueError("incorrect dense payload size")
            ms[name]=dict(offset=base,rows=n,cols=k,group=g,groups=ng,end=target.tell(),wire=m["wire"],
                          dense_record_bytes=g*16+128,tile_columns=32,dense_b0=0,dense_b1=g*8,
                          cfg_zero_book=g*16,cfg_weight_scale=g*16+64,
                          sram_layout=[layout(ng,g,i) for i in (1,2)])
        for name,m in old["extras"].items():
            base=align(target.tell())
            target.write(bytes(base-target.tell()))
            target.write(image[m["offset"]:m["end"]])
            aux[name]=dict(offset=base,end=target.tell(),shape=m["shape"])
        target.write(bytes(align(target.tell(),4096)-target.tell()))
        image.close()
    out.with_suffix(".part").replace(out)
    bytes_=out.stat().st_size
    out.with_suffix(".json").write_text(json.dumps(dict(schema="C30Gen21Dense/1",model=size,format=fmt,group=old["group"],
        sha256=sha256(out),source_sha256=old["sha256"],bytes=bytes_,matrices=ms,extras=aux,
        physical_base=BASE,contexts=[pool(size,bytes_,i) for i in (128,2048)],includes_native_mtp=True,
        tdma=dict(weight_chunk_B=[32768,65536],weight_descriptor_max_B=65536,state_chunks_B=[16384,32768],
                  ddr_page=4096,allows_multiple_descriptor_per_k_chain=True),
        layout_scope="native read-ready immutable data; per-token A/config and model runtime are separate"),indent=2)+"\n")
    print(f"C30_DENSE_PACK_PASS {size} f{fmt} bytes={bytes_} pool2048={pool(size,bytes_,2048)['peak_bytes']}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("c26",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--size",choices=MATS)
    p.add_argument("--format",type=int,choices=(1,2))
    a=p.parse_args()
    for size in (a.size,) if a.size else MATS:
        for f in (a.format,) if a.format else (1,2):
            build(size,f,a.c26/"models"/size,a.out/f"{size}-f{f}-gen21.bin")


if __name__=="__main__":
    main()
