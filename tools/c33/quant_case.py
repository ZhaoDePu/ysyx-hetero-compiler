"""Generate SC-free G64 endpoint cases and exact output bytes for RTL replay."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import struct

from firmware.gen2_npc.build import link_text
from tools.c27.waits import Access, Command, encode_firmware
from tools.c28.plan import make_image
from tools.c30.schedule import transfer
from tools.c33.quant import LINE, Layout, Oracle, program

DDR = 0x800000000
QUANT = 0x10000
OUTPUT = 0x1000000


def vc_descriptor(entry, count, base, shift, outer=0):
    if not (0 <= entry < 512 and 0 < count < 256 and 0 <= base < (1 << 21)
            and not base % LINE and 0 <= outer <= shift <= 15):
        raise ValueError("invalid VC descriptor")
    return entry | count << 9 | 65535 << 18 | base << 34 | shift << 56 | outer << 60


def fixture(out, image, micro, init, oracle, queue_counts, *, output_offset=OUTPUT, **details):
    out.mkdir(parents=True, exist_ok=False)
    for name, value in (("ddr_init.bin", init), ("ddr_expected.bin", oracle),
                        ("npc.bin", image), ("vc.bin", micro),
                        ("mailbox_expected.bin", details.pop("mailbox", b""))):
        (out / name).write_bytes(value)
    stats = dict(outputs=len(oracle), starts=1, sc=0, tcm_bytes=len(image),
                 vc_bytes=len(micro), out=output_offset, queues=[queue_counts.get(i, 0) for i in range(7)],
                 golden_sha256=hashlib.sha256(oracle).hexdigest(), **details)
    (out / "case.json").write_text(json.dumps(stats, indent=2) + "\n")


def constant_moves(queue, source, local, size):
    for row in range(0, size, 65536):
        yield transfer(f"load-quant-constants-{row}", queue, source+row, local+row,
                       min(size-row, 65536))


def generate(out, obj, data):
    if len(data) % (64 * 4):
        raise ValueError("expected contiguous binary32 G64 input")
    values = struct.unpack("<" + "f" * (len(data)//4), data)
    if max(map(abs, values)) > 128:
        raise ValueError("input exceeds the frozen VC ±128 domain")
    layout = Layout(len(values)//64)
    lut = layout.constants()
    dots = layout.offset(3)
    expanded = b"".join(data[i:i+LINE] * 2 for i in range(0, len(data), LINE))
    cases = [Oracle.from_values(values[j:j+64]) for j in range(0, len(values), 64)]
    panel = b"".join(item.panel for item in cases)
    scales = b"".join(struct.pack("<I", item.half).ljust(LINE, b"\0") for item in cases)
    init = expanded.ljust(dots, b"\0") + lut
    r = lambda at, n: Access("sram", at, n)
    w = lambda at, n: Access("sram", at, n, True)
    loads = [transfer("load-live-fp32", 0, DDR, QUANT, len(expanded))]
    loads.extend(constant_moves(1, DDR+dots, QUANT+dots, len(lut)))
    stores = [
        transfer("store-packed-panel", 2, DDR+OUTPUT, QUANT+layout.offset(1), len(panel)),
        transfer("store-fp16-scales", 2, DDR+OUTPUT+len(panel), QUANT+layout.offset(2), LINE,
                 layout.groups, LINE, 8*LINE),
    ]
    for job in loads + stores:
        if not job.logical_bytes:
            raise ValueError("empty DMA")
    quant = Command("vc-g64-quant-pack", 4, (
        r(QUANT, len(expanded)), r(QUANT+dots, len(lut)),
        w(QUANT+layout.offset(1), len(panel)), w(QUANT+layout.offset(2), layout.slot_bytes)))
    commands = [job.cmd for job in loads] + [quant] + [job.cmd for job in stores]
    descs = [job.descriptor for job in loads] + [
        vc_descriptor(0, layout.groups, QUANT, layout.shift, 3)] + [job.descriptor for job in stores]
    records = encode_firmware(commands, descs)
    fixture(out, make_image(link_text(obj), records), program(), init, panel + scales,
            Counter(c.queue for c in commands), groups=layout.groups,
            fp16_scales=[f"0x{group.half:04x}" for group in cases],
            input_max=max(map(abs, values)), sc_program_bytes=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("obj", type=Path)
    p.add_argument("input", type=Path)
    a = p.parse_args()
    generate(a.out, a.obj, a.input.read_bytes())


if __name__ == "__main__":
    main()
