"""Build the C30 live NPC mailbox fixture from two dense F=2, G64 groups."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from firmware.gen2_npc.build import HEADER, TCM, link_text, push, tma

BASE = 0x80000
DDR = 0x800000000
PANEL = (BASE + 1024, BASE + 4096, BASE + 8192)
OUTPUT = BASE + 16384
FIRST = 1_572_864
SECOND_BANK = 1_048_576
RECORDS = HEADER + 128


def tc(output):
    # Two distinct G64 groups, packed F=2, W4+zp, out_s32 and four read credits.
    fields = (
        (BASE + 64, 0), (PANEL[0], 22), (PANEL[1], 44), (PANEL[2], 66),
        (output, 88), (1, 110), (1, 115), (2, 118), (2, 121),
        (0b1010, 124), (2, 128), (1, 158), (1, 159), (1, 160),
        (3, 161), (1, 163), (3, 173), (8, 185), (8, 197), (8, 209),
    )
    return sum(value << bit for value, bit in fields)


def image(code, records, flags, prefix=None):
    header = struct.pack("<III", RECORDS, prefix or len(records), flags)
    blob = code.ljust(HEADER, b"\0") + header.ljust(128, b"\0") + b"".join(records)
    if len(blob) > TCM:
        raise ValueError("mailbox fixture exceeds NPC TCM")
    return blob


def branch(equal_tail, other_tail, equal_count, other_count):
    record = bytearray(64)
    struct.pack_into("<5I", record, 0, FIRST, equal_tail, other_tail,
                     equal_count, other_count)
    struct.pack_into("<I", record, 52, 4)
    return record


def explicit(count):
    record = bytearray(64)
    struct.pack_into("<II", record, 0, count, 512)
    struct.pack_into("<I", record, 52, 3)
    return record


def tcm_binaries(code, board=False):
    load = push(0, tma(DDR, 0, BASE, 257))
    first = push(3, tc(OUTPUT), ((0, 1, True),)) if board else push(3, tc(OUTPUT))
    if board:
        store = push(2, tma(DDR, 20480, OUTPUT, 2), ((3, 1, True),))
        return image(code, [load, first, store], 2)
    dispatch = branch(RECORDS + 2 * 64, RECORDS + 3 * 64, 1, 2)
    outputs = [push(3, tc(OUTPUT + 128 * index)) for index in range(1, 4)]
    return (
        image(code, [first, dispatch, *outputs], 6, prefix=2),
        image(code, [first, outputs[0], explicit(2)], 3),
    )


def sram_input(activation):
    data = bytearray(257 * 64)
    for group in range(2):
        start = 64 + group * 192
        data[start:start + 16] = bytes([0x11]) * 16
        data[start + 64:start + 192] = struct.pack("<H", 0x007f) * 64
        for addr, pattern in zip(PANEL, (activation, (group + 2) * 0x11, 0x22)):
            start = addr - BASE + group * 512
            data[start:start + 512] = bytes([pattern]) * 512
    return bytes(data)


def write_hex(path, data, width):
    path.write_text("".join(
        word[::-1].hex() + "\n"
        for start in range(0, len(data), width)
        for word in [data[start:start + width]]), encoding="ascii")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    obj = out / "npc.o"
    subprocess.run(["clang", "--target=riscv32", "-march=rv32e", "-mabi=ilp32e",
                    "-c", str(Path(__file__).with_name("mailbox_npc.S")),
                    "-o", str(obj)], check=True)
    code = link_text(obj)
    for name, data in zip(("branch", "explicit"), tcm_binaries(code)):
        write_hex(out / f"{name}_tcm.hex", data.ljust(TCM, b"\0"), 64)
    for value in (1, 2):
        write_hex(out / f"input{value}.hex", sram_input(value), 64)
    board = tcm_binaries(code, board=True)
    write_hex(out / "board_tcm.hex", board.ljust(TCM, b"\0"), 64)
    case = out / "mailbox-local"
    case.mkdir(exist_ok=True)
    ddr = sram_input(1)
    gold = struct.pack("<32i", *([FIRST] * 16 + [SECOND_BANK] * 16))
    payload = {"npc": board, "vc": bytes(4), "ddr_init": ddr, "ddr_expected": gold}
    for name, data in payload.items():
        (case / f"{name}.bin").write_bytes(data)
    meta = {
        "c30_step": 6, "ddr_base": hex(DDR), "ddr_aperture_bytes": 32768,
        "ddr_output_offset": 20480, "ddr_read_bytes": len(ddr),
        "ddr_write_bytes": len(gold), "expected_s32": [FIRST, SECOND_BANK],
        "scope": "LD0, dense TC result -> live NPC ACK, ST, final AXI B -> IRQ",
        **{f"{name}_sha256": sha256(data).hexdigest() for name, data in payload.items()},
    }
    (case / "case.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="ascii")
    print(f"RV32E code bytes={len(code)} instructions={len(code)//4} "
          f"active_rows=2 dense_groups=2 ddr_output_offset=20480")


if __name__ == "__main__":
    main()
