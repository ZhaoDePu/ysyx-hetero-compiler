"""Link and audit the RV32E text, immutable schedule and complete C31L table."""
import argparse
import json
from pathlib import Path
import struct

from firmware.gen2_npc.build import elf
from tools.c37.abi import MAX_TCM


def align(n, size=4):
    return (n+size-1)//size*size


def read_instruction(code, offset):
    return struct.unpack_from("<I",code,offset)[0]


def put(code, offset, word):
    struct.pack_into("<I",code,offset,word)


def link_text(path):
    raw=path.read_bytes()
    hdr=struct.unpack_from("<16sHHIIIIIHHHHHH",raw)
    if hdr[0][:7]!=b"\x7fELF\x01\x01\x01" or hdr[1:3]!=(1,243) or hdr[7]!=8:
        raise ValueError("expected a little-endian RV32E relocatable object")
    sections=[struct.unpack_from("<10I",raw,hdr[6]+i*40) for i in range(hdr[12])]

    def payload(index):
        section=sections[index]
        return raw[section[4]:section[4]+section[5]]

    strings=payload(hdr[13])
    named={strings[s[0]:].split(b"\0",1)[0].decode():i for i,s in enumerate(sections)}
    idx=named[".text"]
    if any(s[2]&2 and i!=idx and s[5] for i,s in enumerate(sections)):
        raise ValueError("NPC code may only contain a loadable text section")
    text=bytearray(payload(idx))
    rel=named.get(".rela.text")
    if rel is not None:
        syms=payload(sections[rel][6])
        for at,info,addend in struct.iter_unpack("<IIi",payload(rel)):
            _,target,_,_,_,section=struct.unpack_from("<IIIBBH",syms,(info>>8)*16)
            kind=info&255
            if at%4 or at+4>len(text) or section!=idx:
                raise ValueError("unsupported external NPC reference")
            delta=target+addend-at
            w=read_instruction(text,at)
            if kind==16 and -4096<=delta<4096 and delta%2==0:
                put(text,at,(w&0x1fff07f)|((delta&0x1000)<<19)|((delta&0x7e0)<<20)
                    |((delta&0x1e)<<7)|((delta&0x800)>>4))
            elif kind==17 and -(1<<20)<=delta<1<<20 and delta%2==0:
                put(text,at,(w&4095)|((delta&0x100000)<<11)|((delta&0x7fe)<<20)
                    |((delta&0x800)<<9)|(delta&0xff000))
            elif kind==19 and at+8<=len(text):
                hi=(delta+2048)>>12
                put(text,at,(w&4095)|((hi&0xfffff)<<12))
                w=read_instruction(text,at+4)
                put(text,at+4,(w&0xfffff)|((delta&4095)<<20))
            else:
                raise ValueError(f"unsupported RV32E relocation {kind}")
    return text


def audit(text):
    allowed={0x03,0x13,0x17,0x23,0x33,0x37,0x63,0x67,0x6f,0x73}
    n=0
    for (w,) in struct.iter_unpack("<I",text):
        op=w&127
        rd,rs1,rs2=(w>>7)&31,(w>>15)&31,(w>>20)&31
        f=(w>>12)&7
        if (op not in allowed
            or op in (3,0x13,0x17,0x33,0x37,0x67,0x6f) and rd>=16
            or op in (3,0x13,0x23,0x33,0x63,0x67) and rs1>=16
            or op in (0x23,0x33,0x63) and rs2>=16
            or op==3 and f!=2 and not (f==4 and rs1==3)
            or op==0x23 and f!=2
            or op==0x23 and rs1 not in (1,7)
            or op==0x33 and w>>25 not in (0,0x20)
            or op==0x73 and w not in (0x73,0x100073)):
            raise ValueError(f"invalid RV32E instruction at {n*4:#x}: {w:08x}")
        n+=1
    if not n:
        raise ValueError("empty firmware")
    return n


def image(obj, root, *, base, span, bank, pos, history_valid=0):
    text=link_text(obj)
    d=json.loads((root/"case.json").read_bytes())
    if (base%4096 or span%4096 or base not in (0x40000000,0x800000000)
            or d["pool_bytes"]>span or span>(0x20000000 if base==0x40000000 else 0x60000000)):
        raise ValueError("DDR relocation outside a valid reserved aperture")
    table=(root/"C31L.bin").read_bytes()
    dictionary=(root/"dictionary.bin").read_bytes()
    dn,attn,head=((root/f"{name}.recipe").read_bytes() for name in ("dn","attn","head"))
    data_at=align(len(text),64)
    historic=(root/"history.recipe").read_bytes() if d.get("context_ready") else b""
    if not historic and pos or historic and not 0<=pos<128:
        raise ValueError("position outside the linked firmware contract")
    hot=(root/"hot.bin").read_bytes() if (root/"hot.bin").is_file() else b""
    params_bytes=(80 if historic else 72)+(4 if hot else 0)
    if hot and not historic:
        raise ValueError("native hot templates require the dynamic context header")
    cache=d.get("cached_history",False)
    if (cache and not (hot and historic and 0<=history_valid<=pos)
            or not cache and history_valid):
        raise ValueError("invalid decoded-history lineage")
    params_bytes+=4 if cache else 0
    c31l_at=data_at+params_bytes
    dict_at=c31l_at+len(table)
    dn_at=dict_at+len(dictionary)
    attn_at=dn_at+len(dn)
    head_at=attn_at+len(attn)
    history_at=head_at+len(head)
    hot_at=align(history_at+len(historic))
    end=hot_at+len(hot) if hot else history_at+len(historic)
    hi=(data_at+2048)>>12
    if [read_instruction(text,x) for x in (0,4,8)]!=[0x00004137,0x00000537,0x00050513]:
        raise ValueError("unexpected RV32E entry stub")
    put(text,4,(hi<<12)|0x537)
    put(text,8,((data_at&4095)<<20)|0x50513)
    stack=d["tcm_reserved_stack"]
    code_record=dict(code_bytes=len(text),header_bytes=params_bytes,table_bytes=len(table),
                     dictionary_bytes=len(dictionary),recipe_bytes=len(dn)+len(attn)+len(head)+len(historic),
                     stack_reserved_bytes=stack,required_bytes=align(end)+stack,
                     param_offset=data_at)
    if hot:
        code_record["hot_template_bytes"]=len(hot)
    if align(end)+stack>MAX_TCM:
        raise ValueError(f"TCM capacity exceeded: {code_record}")
    params=struct.pack("<18I",0x50373343,c31l_at,dict_at,len(dictionary)//4,dn_at,attn_at,head_at,
                       d["pool_bytes"],base&0xffffffff,base>>32,d["constants"],d["scratch"],
                       d["hidden"],d["second_hidden"],d["state"],d["kv"],bank,pos)
    if historic:
        params+=struct.pack("<II",history_at,d["theta"])
    if hot:
        params+=struct.pack("<I",hot_at)
    if cache:
        params+=struct.pack("<I",history_valid)
    data=text.ljust(data_at,b"\0")+params+table+dictionary+dn+attn+head+historic
    if hot:
        data=data.ljust(hot_at,b"\0")+hot
    audit(text)
    return data.ljust(align(len(data)),b"\0"),code_record


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("object",type=Path)
    p.add_argument("recipe",type=Path)
    p.add_argument("--base",type=lambda x:int(x,0),default=0x40000000)
    p.add_argument("--span",type=lambda x:int(x,0),default=0x20000000)
    p.add_argument("--bank",type=int,choices=(0,1),default=0)
    p.add_argument("--pos",type=int,default=0)
    p.add_argument("--history-valid",type=int,default=0)
    a=p.parse_args()
    blob,report=image(a.object,a.recipe,base=a.base,span=a.span,bank=a.bank,pos=a.pos,history_valid=a.history_valid)
    (a.recipe/"npc.bin").write_bytes(blob)
    (a.recipe/"npc.elf").write_bytes(elf(blob))
    (a.recipe/"tcm.json").write_text(json.dumps(report,indent=2)+"\n")
    c=json.loads((a.recipe/"case.json").read_bytes())
    plan=struct.pack("<11I",0x50373343,c["cap_required"],c["weights_bytes"],c["pool_bytes"],
                     c["constants"],c["hidden"],c["result"],(a.recipe/"constants.bin").stat().st_size,
                     (a.recipe/"input.bin").stat().st_size,report["param_offset"],int(c.get("context_ready",False)))
    (a.recipe/"load.bin").write_bytes(plan)
    print(json.dumps(report))
