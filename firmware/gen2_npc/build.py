"""Build a flat RV32E TCM image, audit instructions, and emit an ELF32 wrapper."""
import argparse
import json
from pathlib import Path
import struct
import subprocess

TCM=16384
HEADER=1024
W=struct.Struct("<I")


def audit(code):
    allowed={0x03,0x13,0x23,0x33,0x37,0x63,0x67,0x6f,0x73}
    if len(code)%4 or not code or len(code)>HEADER:
        raise ValueError("invalid flat text length")
    for pc,(w,) in enumerate(struct.iter_unpack("<I",code)):
        op=w&127
        f=(w>>12)&7
        dst,s1,s2=(w>>7)&31,(w>>15)&31,(w>>20)&31
        if op not in allowed or (w&3)!=3 or (op==0x73 and w not in (0x73,0x100073)):
            raise ValueError(f"prohibited ISA at word {pc}")
        if op in (0x03,0x13,0x33,0x37,0x67,0x6f) and dst>=16:
            raise ValueError(f"non-RV32E destination at {pc}")
        if op in (0x03,0x13,0x23,0x33,0x63,0x67) and s1>=16:
            raise ValueError(f"non-RV32E rs1 at {pc}")
        if op in (0x23,0x33,0x63) and s2>=16:
            raise ValueError(f"non-RV32E rs2 at {pc}")
        if op in (3,0x23) and f!=2:
            raise ValueError(f"non-word I/O at {pc}")
        if op==0x33 and (f!=0 or w>>25):
            raise ValueError(f"unexpected OP mode at {pc}")
        if op==0x13 and (f not in (0,1,7) or (f==1 and w>>25)):
            raise ValueError(f"unexpected OP-IMM mode at {pc}")
        if (op==0x63 and f not in (0,1,6)) or (op==0x67 and f!=0):
            raise ValueError(f"unsupported branch type {pc}")


def link_text(obj):
    data=obj.read_bytes()
    hdr=struct.unpack_from("<16sHHIIIIIHHHHHH",data)
    if hdr[0][:7]!=b"\x7fELF\x01\x01\x01" or hdr[1:3]!=(1,243) or hdr[7]!=8:
        raise ValueError("expected RISC-V 32E relocatable object")
    sec=[struct.unpack_from("<10I", data,hdr[6]+i*40) for i in range(hdr[12])]
    def payload(s):
        t=sec[s]
        return data[t[4]:t[4]+t[5]]
    strings=payload(hdr[13])
    sections={strings[s[0]:].split(b"\0",1)[0].decode():i for i,s in enumerate(sec)}
    text=bytearray(payload(sections[".text"]))
    if ".rela.text" in sections:
        reloc=sections[".rela.text"]
        symtab=payload(sec[reloc][6])
        for off,info,addend in struct.iter_unpack("<IIi",payload(reloc)):
            sym=struct.unpack_from("<IIIBBH",symtab,16*(info>>8))
            if sym[-1]!=sections[".text"] or off+4>len(text):
                raise ValueError("relocation escapes text")
            d=sym[1]+addend-off
            word=W.unpack_from(text,off)[0]
            if info&255==16 and -4096<=d<4096 and d%2==0:
                word=(word&0x1fff07f)|((d&0x1000)<<19)|((d&0x7e0)<<20)|((d&0x1e)<<7)|((d&0x800)>>4)
            elif info&255==17 and -(1<<20)<=d<1<<20 and d%2==0:
                word=(word&4095)|((d&0x100000)<<11)|((d&0x7fe)<<20)|((d&0x800)<<9)|(d&0xff000)
            else:
                raise ValueError("unknown or out of range relocation")
            W.pack_into(text,off,word)
    audit(text)
    return bytes(text)


def elf(image):
    ident=b"\x7fELF\1\1\1"+bytes(9)
    hdr=struct.pack("<16sHHIIIIIHHHHHH",ident,2,243,1,0,52,0,8,52,32,1,0,0,0)
    segment=struct.pack("<8I",1,128,0,0,len(image),len(image),5,4)
    return (hdr+segment).ljust(128,b"\0")+image


def tma(segment,offset,local,beats,*,window=0):
    if not 0<=segment<1<<48 or not 0<=offset<1<<32 or (segment+offset+64*beats)>1<<48:
        raise ValueError("external TMA span outside 48 bits")
    if (segment|offset|local)&63 or not 1<=beats<=4096 or not 16384<=local<=2097152-64*beats or not 0<=window<8:
        raise ValueError("TMA span is unaligned or overlaps TCM")
    return segment|(offset<<48)|(local<<80)|((beats-1)<<102)|(window<<250)


def sc(pc,ptr,mask):
    if pc%4 or not 0<=pc<4096 or ptr%16 or not 0x180000<=ptr<0x200000 or not 1<=mask<=15:
        raise ValueError("SC geometry")
    return pc|(ptr<<32)|(mask<<64)


def push(queue,descriptor,waits=()):
    if not 0<=queue<7 or not 0<=descriptor<1<<256 or len(waits)>3:
        raise ValueError("VQ fields")
    control=queue
    values=[0,0,0]
    for i,(q,value,relative) in enumerate(waits):
        if not 0<=q<7 or not 0<=value<1<<32 or (relative and not value):
            raise ValueError("VQ dependency")
        control|=1<<(3+i) | int(relative)<<(6+i) | q<<(13+3*i)
        values[i]=value
    return descriptor.to_bytes(32,"little")+struct.pack("<8I",control,*values,0,0,0,0)


def fence(mask=127):
    return bytes(32)+struct.pack("<8I",0,mask,0,0,0,2,0,0)


def wait(q,ticket):
    return bytes(32)+struct.pack("<8I",q,ticket,0,0,0,1,0,0)


def plan(mode,accepted):
    if mode=="tma":
        return ([push(0,tma(0x800000000,0,0x4000,1)),push(2,tma(0x800000000,64,0x4000,1),
                                                             ((0,1,True),)),fence()],{0:[]},0,0)
    records=[]
    for slot,base in enumerate((0x80000,0x100000)):
        epoch=slot+1
        records += [
            push(0,tma(0x800000000,slot*4096,base,1)),
            push(1,tma(0x800000000,slot*4096+64,base+64,1)),
            push(3,base,((0,epoch,False),(1,epoch,False))),
            push(4,base+128,((3,epoch,False),)),
            push(2,tma(0x800000000,slot*4096+128,base+128,1),((4,epoch,False),)),
            push(5,sc(0,0x180000,1),((4,epoch,False),)),
            push(6,base+256,((2,epoch,False),(5,epoch,False))),
        ]
    records += [wait(6,2),fence()]
    # Local control fixture. Each prefix replay takes the original S0 pointer
    # and publishes a single descriptor only after the bounded replay fences.
    prefixes={0:[]}
    for j in range(1,5):
        extra=[] if j==4 else [push(4,0x4000+(i<<8)) for i in range(j)]
        prefixes[j]=extra+[fence(),push(6,0x10000|j)]
    return records,prefixes,accepted,4


def image(text,mode,accepted):
    records,prefixes,take,width=plan(mode,accepted)
    header=[HEADER+128,len(records),take,width,*([0]*18)]
    data=bytearray(b"".join(records))
    for j,x in prefixes.items():
        header[4+2*j:6+2*j]=[HEADER+128+len(data),len(x)]
        data.extend(b"".join(x))
    result=text.ljust(HEADER,b"\0")+struct.pack("<22I",*header).ljust(128,b"\0")+data
    if len(result)>TCM:
        raise ValueError("TCM plan exceeds 16 KiB")
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--mode",choices=("tma","queue-fixture"),default="tma")
    parser.add_argument("--accepted",type=int,choices=range(5),default=2)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    here=Path(__file__).parent
    obj=args.out/"npc.o"
    subprocess.run(["clang","--target=riscv32","-march=rv32e","-mabi=ilp32e","-c",str(here/"npc.S"),"-o",str(obj)],check=True)
    code=link_text(obj)
    flat=image(code,args.mode,args.accepted)
    accepted=W.unpack_from(flat,HEADER+8)[0]
    (args.out/"npc_bringup.bin").write_bytes(flat)
    (args.out/"npc_bringup.elf").write_bytes(elf(flat))
    (args.out/"npc_bringup.hex").write_text("".join(f"{w[0]:08x}\n" for w in struct.iter_unpack("<I",flat)))
    (args.out/"npc_audit.json").write_text(json.dumps(dict(isa="rv32e/ilp32e",elf_flags=8,
                 executable_bytes=len(code),instructions=len(code)//4,stack_bytes=1024,tcm_bytes=len(flat),
                 mode=args.mode,accepted=accepted),indent=2)+"\n")

if __name__=="__main__":
    main()
