"""Execute the linked v3.2 RV32E program against the frozen Binding/MMIO layout."""
import argparse
import json
from pathlib import Path
import struct

from tools.c43.npc import run_rv32e
from tools.c44.binding import BINDING, BOARD


def test(image, case):
    image=bytearray(image)
    if len(image)!=16384:
        raise ValueError("not a 16 KiB image")
    binding=struct.unpack_from("<18I",image,BINDING)
    desired=(0x32424e47,BOARD,BOARD+16,BOARD+20,BOARD+16,BOARD+256,0x30002)
    if binding[:7]!=desired or any(binding[9:]):
        raise ValueError("bad §9 Binding")
    if case=="binding":
        struct.pack_into("<I",image,BINDING,0)
    if case=="minor2":
        struct.pack_into("<I",image,4,0x30002)
    struct.pack_into("<I",image,BINDING+32,8)
    status_reads=[]
    writes=[]
    def read(addr):
        if addr<16384:
            return struct.unpack_from("<I",image,addr)[0]
        relative=addr-BOARD
        if relative==20:
            status_reads.append(addr)
            if case=="idle": return 1
            if case=="fault" and len(status_reads)>1: return 8
            if len(status_reads)>=4 and case not in ("timeout","fault"):
                epoch=100 if case=="stale-status" else 101
                return (epoch<<8)|37
            return 2|(101<<8)
        return {0:0x5a313547,4:0x30001 if case=="old-abi" else 0x30002,
                8:0 if case=="caps" else 0xfff,28:101,
                256:0x80000001|((100 if case=="stale-mail" else 101)<<8)}[relative]

    def write(addr,value):
        writes.append((addr,value))

    count=run_rv32e(read,write)
    assert writes==([(BOARD+16,2)] if case in ("fault","timeout","stale-status","stale-mail") else [])
    if case in ("ok","minor2"):
        assert len(status_reads)==4
    print(json.dumps({"case":case,"instructions":count,"writes":len(writes)}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path)
    a=p.parse_args()
    for scenario in ("ok","binding","old-abi","minor2","caps","idle","fault","timeout","stale-status","stale-mail"):
        test(a.image.read_bytes(),scenario)
