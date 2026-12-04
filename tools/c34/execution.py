"""Compact single-START NPC chains for live layer replay."""
import struct

from firmware.gen2_npc.build import HEADER, link_text
from tools.c33.ffn_graph import Graph

RTILE = 36
RESULT = 0x3000000


def compact(row):
    if len(row) != 64:
        raise ValueError("wrong source record size")
    control, arg, d1, d2, d3, op, reserved1, reserved2 = struct.unpack_from("<8I", row, 32)
    if d1 or d2 or d3 or reserved1 or reserved2 or op not in (0, 2, 5):
        raise ValueError("dependencies or record type cannot be compacted")
    if op in (0, 5) and arg or op == 0 and not 0 <= control <= 6:
        raise ValueError("invalid compact PUSH or repeat")
    if op == 2 and (control or not 0 < arg < 128):
        raise ValueError("invalid compact FENCE")
    prefix = struct.pack("<I", (arg if op == 2 else
                                  struct.unpack_from("<I", row)[0] if op == 5 else control) | op<<8)
    if op == 5 and not 0 < struct.unpack_from("<I",row)[0] < 256:
        raise ValueError("projection repeat count out of range")
    return prefix + (row[:32] if op == 0 else b"")


class LayerGraph(Graph):
    def external(self, data, alignment=64):
        start = (len(self.init)+alignment-1)//alignment*alignment
        if start+len(data) > RESULT:
            raise ValueError("immutable DDR overlaps generated state")
        self.init.extend(bytes(start-len(self.init)))
        self.init.extend(data)
        return start

    def output(self, data):
        if len(data) % 64:
            raise ValueError("DDR state write requires full lines")
        start = RESULT+len(self.gold)
        self.gold.extend(data)
        return start

    def image(self, obj):
        text = link_text(obj)
        begin = HEADER+64
        rows = b"".join(compact(row) for row in self.records)
        end = begin+len(rows)
        if end > 16384:
            raise ValueError(f"compact C34 chain exceeds TCM: {len(self.records)} records")
        meta = struct.pack("<II", begin, end).ljust(64, b"\0")
        return (text.ljust(HEADER, b"\0")+meta+rows).ljust((end+63)//64*64, b"\0")
