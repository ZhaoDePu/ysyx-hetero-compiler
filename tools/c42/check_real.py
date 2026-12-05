"""Check real L0 DNE and vocabulary tiles with stdlib and the Gen3 C99 library."""
import argparse
import ast
import ctypes as ct
from pathlib import Path
import struct
from zipfile import ZipFile


def array(z, name):
    content = z.read(name + ".npy")
    if content[:8] != b"\x93NUMPY\x01\x00":
        raise ValueError("expected NPY version 1")
    size = int.from_bytes(content[8:10], "little")
    header = ast.literal_eval(content[10:10+size].strip().decode("ascii"))
    if header["fortran_order"]:
        raise ValueError("expected C-contiguous arrays")
    return content[10+size:]


def cross_row(z0, z1, lib, h, r):
    index = (h*128+r)*128*4
    offset = (h*128+r)*4
    old = array(z0,"state_before")[index:index+512]
    k = b"".join(array(z,"key")[512*h:512*(h+1)] for z in (z0,z1))
    q = b"".join(array(z,"query")[512*h:512*(h+1)] for z in (z0,z1))
    scalar = [b"".join(array(z,name)[i:i+4] for z in (z0,z1))
              for name,i in (("value",offset),("alpha",h*4),("beta",h*4))]
    original = [array(z,"state_after")[index:index+512] for z in (z0,z1)]
    gold = b"".join(array(z,"dn")[offset:offset+4] for z in (z0,z1))
    for prefix in (1,2):
        row=ct.create_string_buffer(512)
        out=ct.create_string_buffer(8)
        if (lib.gen3_dne_row(old,k,q,*scalar,2,prefix,0,1,row,out)
            or row.raw!=original[prefix-1] or out.raw!=gold):
            raise ValueError("true sequential DNE prefix mismatch")


def head_block(z,first,lib):
    hidden=array(z,"activation")
    raw=(ct.c_int32*16)()
    audit=(ct.c_uint64*3)()
    if lib.gen3_tc_w4(array(z,f"weight_{first}"),array(z,f"meta_{first}"),
                       16,len(hidden)//4,1,hidden,raw,audit):
        raise ValueError("real head tile projection rejected")
    scores=struct.pack("<16f",*(x/65536 for x in raw))
    if scores!=array(z,f"logits_{first}"):
        raise ValueError(f"vocabulary tile {first} mismatch")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("library",type=Path)
    a=p.parse_args()
    lib=ct.CDLL(str(a.library.resolve()))
    lib.gen3_dne_row.argtypes=[ct.c_void_p]*6+[ct.c_uint]*2+[ct.c_int]*2+[ct.c_void_p]*2
    lib.gen3_tc_w4.argtypes=[ct.c_void_p]*2+[ct.c_uint]*3+[ct.c_void_p]*3
    rows=tiles=0
    for path in sorted(p for p in a.directory.glob("real-vectors-*") if p.is_dir()):
        with (ZipFile(path/"L00-pos0.npz") as z0, ZipFile(path/"L00-pos1.npz") as z1):
            for h,r in ((0,0),(7,63),(15,127)):
                cross_row(z0,z1,lib,h,r)
                rows+=1
        for window in sorted(path.glob("head-*-windows.npz")):
            with ZipFile(window) as z:
                for name in z.namelist():
                    if name.startswith("logits_"):
                        head_block(z,int(name.removeprefix("logits_").removesuffix(".npy")),lib)
                        tiles+=1
    if rows!=6 or tiles<16:
        raise ValueError("incomplete bundle of actual inputs")
    print(f"Real C41 DNE M=2 prefix rows: {rows}; real vocabulary OC16 tiles: {tiles}; exact")


if __name__=="__main__":
    main()
