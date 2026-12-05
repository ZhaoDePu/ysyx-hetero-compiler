"""Link G3MC at TCM zero and audit the actual RV32E monitor binary."""
import argparse
import json
from pathlib import Path
import struct

from tools.c43.abi import unpack_program

ENTRY=0x3280
CONTROL=0x3b00
STACK=0x3c00
LIMIT=0x4000
WORDS=struct.Struct("<I")
MASK=(1<<32)-1


def compose(program, code):
    unpack_program(program)
    if len(program)>ENTRY or not code or len(code)%4 or ENTRY+len(code)>CONTROL:
        raise ValueError("TCM plan or code exceeds linked reservation")
    return (program.ljust(ENTRY,b"\0")+code).ljust(LIMIT,b"\0")


def sign(d,n):
    return d-(1<<n) if d&(1<<(n-1)) else d


def simulate(combined,case):
    # C43 test transport addresses. Kept out of the production binary.
    image=bytearray(combined)
    magic,abi,caps,status,start,cancel,epoch,mail,ack=range(0x100000,0x100024,4)
    registers={magic:0x5a313547,abi:0x30001,caps:0xfff,status:1,epoch:41,mail:198}
    if case=="version":
        registers[abi]=0x30000
    if case=="capability":
        registers[caps]=0x7ff
    struct.pack_into("<18I",image,CONTROL,0x4e503331,16,magic,abi,caps,status,start,
                     cancel,epoch,mail,ack,1,2,4,8,0,0,0)
    writes=[]
    polls=0

    def load(addr):
        nonlocal polls
        if addr<LIMIT:
            return WORDS.unpack_from(image,addr)[0]
        if addr==status and start in writes:
            polls+=1
            if case=="fault":
                return 4
            if polls>3 and case=="ok":
                registers[epoch]=42
                return 10
        return registers[addr]

    def store(addr,value):
        if addr<LIMIT:
            WORDS.pack_into(image,addr,value)
        else:
            if addr not in (start,cancel,ack) or value!=1:
                raise ValueError("unbound hardware register")
            writes.append(addr)
            if addr==ack and (case!="ok" or polls<=3):
                raise ValueError("ack before DMA drain")

    steps=run_rv32e(load,store)
    expected={"ok":(0,[start,ack]),"fault":(2,[start,cancel]),
              "timeout":(2,[start,cancel]),"version":(1,[]),"capability":(1,[])}[case]
    result=load(CONTROL+68),writes
    if result!=expected or (case=="ok" and (load(CONTROL+60),load(CONTROL+64))!=(198,42)):
        raise ValueError(f"NPC outcome {result} != {expected}")
    return steps


def run_rv32e(load,store):
    x=[0]*16
    pc=ENTRY
    def reg(i):
        if i>=16:
            raise ValueError("non-RV32E register")
        return x[i]

    for steps in range(4000):
        ins=load(pc)
        if ins==0x00100073:
            return steps+1
        op,rd,f,ra,rb=ins&127,ins>>7&31,ins>>12&7,ins>>15&31,ins>>20&31
        imm=sign(ins>>20,12)
        nxt=pc+4
        val=None
        if op==0x37: val=ins&~4095
        elif op==0x03 and f==2: val=load((reg(ra)+imm)&MASK)
        elif op==0x23 and f==2: store((reg(ra)+sign((ins>>25<<5)|rd,12))&MASK,reg(rb))
        elif op==0x13:
            if f==0: val=reg(ra)+imm
            elif f==5 and ins>>25==0: val=reg(ra)>>rb
            elif f==7: val=reg(ra)&imm
        elif op==0x33 and ins>>25==0:
            if f==6: val=reg(ra)|reg(rb)
            elif f==7: val=reg(ra)&reg(rb)
        elif op==0x63 and f in (0,1,5,6):
            a,b=reg(ra),reg(rb)
            take={0:a==b,1:a!=b,5:sign(a,32)>=sign(b,32),6:a<b}[f]
            d=(ins>>31<<12)|(ins>>7&1)<<11|(ins>>25&63)<<5|(ins>>8&15)<<1
            if take: nxt=pc+sign(d,13)
        elif op==0x6f:
            val=nxt
            d=(ins>>31<<20)|(ins>>12&255)<<12|(ins>>20&1)<<11|(ins>>21&1023)<<1
            nxt=pc+sign(d,21)
        elif op==0x67 and f==0:
            val,nxt=nxt,(reg(ra)+imm)&~1
        elif op!=0x0f:
            raise ValueError(f"unknown NPC instruction {ins:08x} at {pc:x}")
        if val is not None and rd:
            reg(rd)
            x[rd]=val&MASK
        pc=nxt
    raise ValueError("NPC proof exceeded instruction limit")


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("program",type=Path)
    a.add_argument("firmware",type=Path)
    a.add_argument("output",type=Path)
    a.add_argument("--simulate",action="store_true")
    p=a.parse_args()
    plan=p.program.read_bytes()
    code=p.firmware.read_bytes()
    data=compose(plan,code)
    p.output.write_bytes(data)
    result=dict(plan=len(plan),text=len(code),rodata=0,data=0,bss=0,boot_no_load=72,
                reserved_stack=LIMIT-STACK,entry=ENTRY,image=len(data))
    if p.simulate:
        result["rv32e_instructions"]={case:simulate(data,case)
                                     for case in ("ok","fault","timeout","version","capability")}
    print(json.dumps(result))


if __name__=="__main__":
    main()
