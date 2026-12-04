"""Dictionary-coded shared DN, attention, and vocabulary NPC recipes."""
from collections import Counter
from dataclasses import dataclass
import struct

from tools.c34.execution import compact
from tools.c37.abi import SRAM_FIRST, SRAM_END

DDR = 0x800000000
SLOT = 1 << 26
ADDR = (1 << 48) - 1


@dataclass(frozen=True)
class Part:
    kind: int
    words: tuple = ()


def symbol(binding, offset):
    if not 0 <= binding < 32 or offset & 63 or not 0 <= offset < (SLOT << 6):
        raise ValueError(f"unrepresentable DDR binding/offset {binding} {offset:#x}")
    return (binding << 26) | (offset >> 6)


def extent(d):
    beat_count = 1 + ((d >> 102) & 4095)
    rows = (d >> 114) & 4095
    planes = (d >> 126) & 4095
    return 64*beat_count + rows*((d >> 138)&0xffffff) + planes*((d >> 162)&0xffffff)


def rows(graph, bind):
    result=[]
    end_delta=0
    for index, raw in enumerate(graph.records):
        if index in graph.runs:
            control,stride=struct.unpack("<II",graph.runs[index])
            kind=138 if index in getattr(graph,"position_runs",()) else (133 if control&256 else 134)
            result.append(Part(kind,(control&255,stride)))
            end_delta=126 if kind==138 else (control&255)-1
            end_delta*=stride
            continue
        code=compact(raw)
        control=struct.unpack_from("<I",code)[0]
        if control>>8==2:
            result.append(Part(control&127))
            continue
        queue=control&7
        if queue>4 or len(code)!=36:
            raise ValueError("unsupported compact command")
        desc=int.from_bytes(code[4:],"little")
        if queue<3:
            if desc>>230 or (desc>>48)&0xffffffff:
                raise ValueError("unsupported TMA flags or byte offset")
            addr=(desc&ADDR)-DDR
            width=64*(1+((desc>>102)&4095))
            rows=(desc>>114)&4095
            planes=(desc>>126)&4095
            local=(desc>>80)&0x3fffff
            local_end=local+width+rows*((desc>>186)&0x3fffff)+planes*((desc>>208)&0x3fffff)
            if local&63 or not SRAM_FIRST<=local<local_end<=SRAM_END:
                raise ValueError("TMA rectangle overlaps reserved TCM or exceeds SRAM")
            selector,delta=bind(addr,extent(desc)+end_delta)
            desc=(desc&~ADDR)|symbol(selector,delta)
        else:
            if queue==3:
                groups=((desc>>163)&1023)+1
                for lane,lines in enumerate((3,8,8,8,2)):
                    base=(desc>>(22*lane))&0x3fffff
                    step=((desc>>(173+lane*12))&4095) if lane<4 else 0
                    if base&63 or not SRAM_FIRST<=base<base+64*(lines+(groups-1)*step)<=SRAM_END:
                        raise ValueError("TC operand overlaps reserved TCM or exceeds SRAM")
            end_delta=0
        words=struct.unpack("<8I",desc.to_bytes(32,"little"))
        mode=((desc>>64)&3) if queue==4 and not (desc>>66)&1 else 0
        result.append(Part(132 if not mode else 134+mode,words) if queue==4
                      else Part(128+queue,words))
    return result+[Part(0)]


def _mask(words):
    return sum((1<<n) for n,v in enumerate(words) if v)


def encode(recipes):
    counts=Counter(w for stream in recipes for record in stream if record.kind>=128 for w in record.words if w)
    common=[w for w,_ in counts.most_common()]
    if len(common)>65536:
        raise ValueError("descriptor dictionary exceeds 16-bit indexes")
    table={w:i for i,w in enumerate(common)}
    encoded=[]
    for stream in recipes:
        out=bytearray()
        for r in stream:
            out.append(r.kind)
            if r.kind in (133,134,138):
                count,stride=r.words
                out.append(count)
                out.extend(_word(stride,table))
            elif r.kind>=128:
                out.append(_mask(r.words))
                for w in r.words:
                    if w:
                        out.extend(_word(w,table))
        encoded.append(bytes(out))
    dictionary=struct.pack(f"<{len(common)}I",*common)
    return dictionary,encoded


def _word(w, table):
    n=table[w]
    return bytes([n]) if n<255 else b"\xff"+struct.pack("<H",n)
