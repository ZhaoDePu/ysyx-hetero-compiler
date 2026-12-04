"""Gen2.2-Final-v2 encodings and portable arithmetic for native VC jobs."""
from dataclasses import dataclass
import math
import struct

from tools.c33.quant_case import vc_descriptor
from tools.vc_asm import check_word

SRAM_FIRST = 0x4000
SRAM_END = 0x200000
PAGE_BYTES = 2048
MAX_TCM = 16384
REQUIRED_CAPS = 0x1F77


def i2f(vd, va):
    if not 0 <= vd < 8 or not 0 <= va < 8:
        raise ValueError("I2F.Q16 accepts v0..v7")
    return 0xd0000000 | vd << 24 | va << 20


def q16_bits(q):
    if not -(1 << 31) <= q < (1 << 31):
        raise ValueError("I2F.Q16 expects a signed 32-bit word")
    return struct.unpack("<I", struct.pack("<f", q * 2**-16))[0]


def _span(base, groups, stride, lines):
    end = base + 64 * ((groups - 1) * stride + lines)
    if base & 63 or not SRAM_FIRST <= base < end <= SRAM_END:
        raise ValueError("VC range outside aligned engine SRAM")
    return base, end


def quant_descriptor(src, dst, scale, groups, *, in_stride=None, a_stride=None, scale_stride=None):
    if not 1 <= groups <= 256:
        raise ValueError("QuantPack batch size must be 1..256")
    packed = groups != 1
    source_step = (4 if packed else 0) if in_stride is None else in_stride
    panel_step = (8 if packed else 0) if a_stride is None else a_stride
    scale_step = (3 if packed and scale is not None else 0) if scale_stride is None else scale_stride
    if any(not 0 <= n < 4096 for n in (source_step, panel_step, scale_step)):
        raise ValueError("QuantPack stride exceeds 12 bits")
    if packed and (0 < source_step < 4 or panel_step < 8 or scale is not None and not scale_step):
        raise ValueError("QuantPack group footprints overlap")
    if scale is None and scale_step:
        raise ValueError("unused QuantPack scale stride must be zero")

    spans = [_span(src, groups, source_step, 4), _span(dst, groups, panel_step, 8)]
    if scale is not None:
        spans.append(_span(scale, groups, scale_step, 1))
    spans.sort()
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        raise ValueError("QuantPack input, panel and scale spans overlap")

    word = src | dst << 22 | 1 << 66
    if scale is not None:
        word |= scale << 44 | 1 << 67
    return word | (groups - 1) << 68 | source_step << 76 | panel_step << 88 | scale_step << 100


def quant_reference(values):
    if len(values) != 64 or not all(math.isfinite(v) for v in values):
        raise ValueError("each QuantPack group needs 64 finite binary32 inputs")
    u = [min(2147483584, math.floor(abs(v) * 65536.0 + 0.5)) for v in values]
    step = max(1, (max(u) + 63) // 127)
    a = bytes(((-1 if v < 0 else 1) * min(127, (mag + step // 2) // step)) & 255
              for v, mag in zip(values, u))
    return (b"".join(a[i:i+8].ljust(64, b"\0") for i in range(0,64,8)),
            struct.pack("<e", step * 2**-16).ljust(64, b"\0"))


@dataclass(frozen=True)
class Entry:
    page: int
    pc: int

    def descriptor(self, base, work, shift, outer=0, *, mailbox=None):
        if self.page not in (0,1) or not 0 <= self.pc < 512 or base < SRAM_FIRST:
            raise ValueError("invalid VC entry or reserved SRAM")
        if mailbox not in (None, "word", "index"):
            raise ValueError("unknown VC publication mode")
        return (vc_descriptor(self.pc, work, base, shift, outer) | self.page << 67
                | (mailbox is not None) << 64 | (mailbox == "index") << 65)


def check_macro(raw):
    if not raw or len(raw) % 4:
        raise ValueError("partial VC word")
    words = [w for (w,) in struct.iter_unpack("<I", raw)]
    depth = []
    at = 0
    for i, w in enumerate(words):
        op = w >> 28
        depth.append(at)
        if op == 13:
            if w & 0x088fffff:
                raise ValueError("nonzero I2F.Q16 reserved field")
        else:
            check_word(w)
        if op == 5:
            at += 1
        elif op == 6:
            at -= 1
        if not 0 <= at <= 2 or (op == 0) != (i == len(words)-1):
            raise ValueError("unbalanced VC macro or unexpected END")
    if at:
        raise ValueError("unterminated VC loop")
    for i, w in enumerate(words):
        if w >> 28 == 11:
            target = i + 1 + (w & 255)
            if target >= len(words) or depth[target] != depth[i]:
                raise ValueError("VC branch leaves macro or loop")


def link_pages(pages):
    if len(pages) != 2:
        raise ValueError("Gen2.2 VC uses two static pages")
    entries = {}
    linked = bytearray()
    for page, macros in enumerate(pages):
        contents = bytearray()
        for name, raw in macros.items():
            if name in entries or len(contents) + len(raw) > PAGE_BYTES:
                raise ValueError("duplicate VC macro or macro crosses page")
            check_macro(raw)
            entries[name] = Entry(page, len(contents)//4)
            contents.extend(raw)
        linked.extend(contents.ljust(PAGE_BYTES, b"\0"))
    return bytes(linked), entries
