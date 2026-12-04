"""Bounded NPC replay loops over native segments with a runtime byte stride."""
import struct

from firmware.gen2_npc.build import HEADER, link_text, push
from tools.c34.execution import LayerGraph, RESULT, compact

BASE = 0x800000000
APERTURE = 0x18000000


class ReplayGraph(LayerGraph):
    aperture = APERTURE
    def __init__(self, raw, result=RESULT):
        super().__init__(raw)
        self.runs = {}
        self.fixed = set()
        self.result = result

    def external(self, data, alignment=64):
        start = (len(self.init)+alignment-1)//alignment*alignment
        if start+len(data) > self.result:
            raise ValueError("immutable DDR overlaps generated state")
        self.init.extend(bytes(start-len(self.init)))
        self.init.extend(data)
        return start

    def output(self, data):
        if len(data) % 64 or self.result+len(self.gold)+len(data) > self.aperture:
            raise ValueError("DDR output outside the reserved aperture")
        start = self.result+len(self.gold)
        self.gold.extend(data)
        return start


    def stepped(self, count, stride, first, second, queue, compute):
        """Emit two LDs followed by one VC update or mailbox-producing TC tile."""
        if not 1 <= count <= 255 or not 0 < stride < self.aperture or stride % 64 or queue not in (3,4):
            raise ValueError("invalid native repeat")
        for d in (first, second):
            seg = d & ((1 << 48)-1)
            if not BASE <= seg < BASE+self.aperture-(count-1)*stride or (d>>48) & 0xffffffff:
                raise ValueError("native repeat may carry out of the DDR segment")
        if queue == 3 and ((compute >> 88) & 0x3fffff)+(count-1)*256+128 > 2<<20:
            raise ValueError("repeated TC output outside SRAM")
        self.fixed.update(range(len(self.records)+1, len(self.records)+4))
        self.runs[len(self.records)] = struct.pack("<II", count | ((7 if queue == 3 else 6)<<8), stride)
        self.records.extend((b"", push(0, first), push(1, second), push(queue, compute)))
        self.counts.update({0:count, 1:count, queue:count})

    def image(self, obj, c31l=b""):
        code = link_text(obj)
        begin = HEADER+64
        body = bytearray()
        earlier_fixed = 0
        for i, record in enumerate(self.records):
            if i in self.runs:
                body.extend(self.runs[i])
                continue
            row = compact(record)
            kind = row[1]
            if kind == 5:
                earlier_fixed = 3
            if kind == 0 and i not in self.fixed and not earlier_fixed:
                words = struct.unpack_from("<8I", row, 4)
                bits = sum((word != 0) << (18-j) for j, word in enumerate(words))
                row = struct.pack("<I", bits | 0x400 | row[0])
                row += b"".join(struct.pack("<I", word) for word in words if word)
            elif kind == 0 and earlier_fixed:
                earlier_fixed -= 1
            body.extend(row)
        end = begin + len(body)
        param = end if c31l else 0
        if end + len(c31l) > 16384:
            raise ValueError(f"NPC replay requires {end+len(c31l)} B of TCM")
        directory = struct.pack("<III", begin, end, param).ljust(64,b"\0")
        return (code.ljust(HEADER,b"\0")+directory+body+c31l).ljust((end+len(c31l)+63)//64*64,b"\0")
