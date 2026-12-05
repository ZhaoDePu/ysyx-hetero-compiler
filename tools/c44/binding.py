"""Install the 72-byte §9 Binding into a complete 16 KiB TCM image."""
import argparse
from pathlib import Path
import struct

from tools.c43.abi import unpack_program

ENTRY=0x3280
BINDING=0x3b00
STACK=0x3c00
BOARD=0xa0000000
CAPS=0x3f


def compose(program,code,watchdog=50000000,mmio=BOARD):
    h,_,_=unpack_program(program)
    flags=h["program_flags"]
    cap=CAPS | ((1<<11) if flags&1 else 0) | ((1<<6) if flags&2 else 0) | ((1<<7) if flags&4 else 0)
    if len(program)>ENTRY or len(code)>BINDING-ENTRY or not code or len(code)%4:
        raise ValueError("TCM section capacity")
    binding=struct.pack("<18I",0x32424e47,mmio,mmio+16,mmio+20,
                        mmio+16,mmio+256,0x30002,cap,watchdog,*([0]*9))
    return ((program.ljust(ENTRY,b"\0")+code).ljust(BINDING,b"\0")+binding).ljust(16384,b"\0")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("program","code","out"):
        p.add_argument(n,type=Path)
    a=p.parse_args()
    a.out.write_bytes(compose(a.program.read_bytes(),a.code.read_bytes()))
