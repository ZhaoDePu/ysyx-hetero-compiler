"""Lossless C41 native W4+zp repacker for a Gen3 two-stream W-image."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import mmap
from pathlib import Path

import numpy as np

STRIPE=4096
G=64
HEAD="model.language_model.embed_tokens.weight"


def digest(path):
    with path.open("rb") as f:
        from hashlib import file_digest
        return file_digest(f,"sha256").hexdigest()


def align_length(offset,boundary):
    return (-offset)%boundary


def compact(raw, n, k):
    """Preserve C41's four-K panel lane order within each 16-column block."""
    if n<=0 or n%16 or k<=0 or k%256:
        raise ValueError("W4 SoA requires complete 16N×256K blocks")
    groups=k//G
    rec=np.frombuffer(raw,np.uint8).reshape((n+31)//32,groups,1152)
    blocks=n//16
    # Tail B1 is padding in C41 when N/16 is odd; it is absent here.
    values=rec[:,:,:1024].reshape(len(rec),groups,2,512).transpose(0,2,1,3)
    values=np.ascontiguousarray(values).reshape(-1,groups,512)[:blocks]
    scales=rec[:,:,1088:1152].reshape(len(rec),groups,2,32).transpose(0,2,1,3)
    zeros=rec[:,:,1024:1040].reshape(len(rec),groups,2,8).transpose(0,2,1,3)
    meta=np.concatenate((scales,zeros),axis=-1).reshape(-1,groups,40)[:blocks]
    return values,meta


def build(source,out):
    old=json.loads(source.with_suffix(".json").read_bytes())
    if old["schema"]!="C30Gen21Dense/1" or old["format"]!=1 or old["group"]!=64:
        raise ValueError("a C41 native W4+zp G64 image is required")
    if source.stat().st_size!=old["bytes"] or digest(source)!=old["sha256"]:
        raise ValueError("C41 weight SHA-256 mismatch")
    out.mkdir()
    entries={};aux={}
    names=("w4.bin","scale-zp.bin","aux.bin")
    with (source.open("rb") as handle, (out/names[0]).open("wb") as w,
          (out/names[1]).open("wb") as m,(out/names[2]).open("wb") as extra):
        image=mmap.mmap(handle.fileno(),0,access=mmap.ACCESS_READ)
        for name,z in old["matrices"].items():
            n,k=z["rows"],z["cols"]
            first,last=z["offset"],z["end"]
            if first%STRIPE or not (0<=first<last<=len(image)) or last-first!=((n+31)//32)*(k//64)*1152:
                raise ValueError(f"invalid C41 matrix span: {name}")
            w.write(bytes(align_length(w.tell(),STRIPE)))
            weight_at,meta_at=w.tell(),m.tell()
            batch=2048
            for lo in range(0,n,batch):
                count=min(batch,n-lo)
                record_bytes=(k//64)*1152
                at=first+(lo//32)*record_bytes
                span=((count+31)//32)*record_bytes
                values,metadata=compact(image[at:at+span],count,k)
                w.write(values.tobytes());m.write(metadata.tobytes())
            packed=w.tell()-weight_at
            pad=align_length(w.tell(),STRIPE)
            w.write(bytes(pad))
            entries[name]=dict(n=n,k=k,weight_offset=weight_at,meta_offset=meta_at,
                payload_bytes=packed,weight_span_bytes=packed+pad,zero_stripe_pad_bytes=pad,
                metadata_bytes=m.tell()-meta_at)
        for name,z in old["extras"].items():
            extra.write(bytes(align_length(extra.tell(),64)))
            at=extra.tell()
            if not 0<=z["offset"]<z["end"]<=len(image):
                raise ValueError(f"invalid C41 auxiliary span: {name}")
            extra.write(image[z["offset"]:z["end"]])
            aux[name]=dict(offset=at,bytes=extra.tell()-at,shape=z["shape"])
        image.close()
    metadata=dict(schema="C42-W-image-SoA/1",model=old["model"],native_source_sha256=old["sha256"],
                  checkpoint_source_sha256=old["source_sha256"],
                  stripe_bytes=STRIPE,stripe_ports=["HP0","HP1","HP3"],group_k=G,
                  order="OC16, ascending K256, ascending G64, K4-major native lane pairs",
                  metadata_order="OC16, ascending G64, 16 little-endian FP16 scales, 8 packed zp bytes",
                  matrices=entries,aux=aux,
                  files={file:{"bytes":(out/file).stat().st_size,"sha256":digest(out/file)} for file in names})
    (out/"wimage.json").write_text(json.dumps(metadata,indent=2)+"\n")
    return metadata


def verify(source, out):
    """Walk half-panels in native order and independently verify unpacked streams."""
    old=json.loads(source.with_suffix(".json").read_bytes())
    new=json.loads((out/"wimage.json").read_bytes())
    if (old["sha256"]!=new["native_source_sha256"] or digest(source)!=old["sha256"]
        or set(old["matrices"])!=set(new["matrices"]) or set(old["extras"])!=set(new["aux"])):
        raise ValueError("native image identity or symbol set differs")
    paths=[out/name for name in ("w4.bin","scale-zp.bin","aux.bin")]
    for path in paths:
        entry=new["files"][path.name]
        if path.stat().st_size!=entry["bytes"] or digest(path)!=entry["sha256"]:
            raise ValueError(f"W-image stream checksum mismatch: {path.name}")
    groups_verified=0
    with (source.open("rb") as native_file,paths[0].open("rb") as w_file,
          paths[1].open("rb") as m_file,paths[2].open("rb") as aux_file):
        with (mmap.mmap(native_file.fileno(),0,access=mmap.ACCESS_READ) as native,
              mmap.mmap(w_file.fileno(),0,access=mmap.ACCESS_READ) as w,
              mmap.mmap(m_file.fileno(),0,access=mmap.ACCESS_READ) as m,
              mmap.mmap(aux_file.fileno(),0,access=mmap.ACCESS_READ) as auxiliary):
            for name,entry in new["matrices"].items():
                orig=old["matrices"][name]
                n,k=orig["rows"],orig["cols"]
                if (n,k)!=(entry["n"],entry["k"]):
                    raise ValueError(f"matrix shape changed: {name}")
                groups=k//64
                for tile in range(0,n//16,2):
                    at=orig["offset"]+tile//2*groups*1152
                    native_rec=np.ndarray((groups,1152),"u1",native,at)
                    for half in range(min(2,n//16-tile)):
                        idx=(tile+half)*groups
                        weight=np.ndarray((groups,512),"u1",w,entry["weight_offset"]+idx*512)
                        meta=np.ndarray((groups,40),"u1",m,entry["meta_offset"]+idx*40)
                        if not (np.array_equal(weight,native_rec[:,half*512:(half+1)*512])
                            and np.array_equal(meta[:,:32],native_rec[:,1088+half*32:1120+half*32])
                            and np.array_equal(meta[:,32:],native_rec[:,1024+half*8:1032+half*8])):
                            raise ValueError(f"native half-panel differs: {name} / OC16 {tile+half}")
                        groups_verified+=groups
                    del native_rec,weight,meta
                end=entry["weight_offset"]+entry["payload_bytes"]
                pad=entry["zero_stripe_pad_bytes"]
                if entry["weight_offset"]%STRIPE or w[end:end+pad]!=bytes(pad):
                    raise ValueError(f"bad stripe alignment or padding: {name}")
            for name,entry in new["aux"].items():
                orig=old["extras"][name]
                p0,p1=entry["offset"],entry["offset"]+entry["bytes"]
                if auxiliary[p0:p1]!=native[orig["offset"]:orig["end"]]:
                    raise ValueError(f"auxiliary differs: {name}")
    return dict(matrices=len(new["matrices"]),auxiliary=len(new["aux"]),
                oc16_g64_records=groups_verified,byte_differences=0)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    if a.verify:
        print(json.dumps(verify(a.source,a.out)))
    else:
        build(a.source,a.out)
