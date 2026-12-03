"""Build interchangeable NPC firmware probes and summarize measured RTL counters."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess

from firmware.gen2_npc.build import elf, link_text, push, tma
from tools.c28.plan import make_image
from tools.c29.npc_hot import compile_hot


def replace_bits(desc, offset, value, width=22):
    target = ((1 << width) - 1) << offset
    if value < 0 or value >= (1 << width):
        raise ValueError("descriptor field overflow")
    return (desc & ~target) | (value << offset)


def projection(record, repeats=16):
    """A realistic 32-output projection scheduling block, not a model run."""
    jobs = []
    source = int(record["descriptor"], 0)
    # Input SRAM lines for A, scales and config are the fixed ones in the
    # original case. TMA moves two B0/B1 blocks per projection slot.
    source = replace_bits(source, 110, 1, 5)
    for i in range(repeats):
        base = 0x080000 + i * 4096
        out = 0x0C8000 + i * 512
        jobs.append(push(0, tma(0x800000000, i * 4096, base, 64)))
        for pair in range(2):
            descriptor = replace_bits(source, 44, base + pair * 1024)
            descriptor = replace_bits(descriptor, 66, base + 2048 + pair * 1024)
            descriptor = replace_bits(descriptor, 88, out + pair * 256)
            jobs.append(push(3, descriptor, [(0, 1, True)]))
    return jobs


def image(code, records):
    # Preserve the baseline NPC's alternate-record table layout. make_image
    # leaves unused branches zero and reuses the C28 TCM bounds check.
    return make_image(code, b"".join(records))


def assemble(source, obj):
    subprocess.run(["clang", "--target=riscv32", "-march=rv32e", "-mabi=ilp32e", "-c",
                    str(source), "-o", str(obj)], check=True)
    return link_text(obj)


def write_probe(folder, firmware, records):
    folder.mkdir()
    (folder / "npc.bin").write_bytes(firmware)
    (folder / "npc.elf").write_bytes(elf(firmware))
    (folder / "npc.hex").write_text("".join(f"{v:08x}\n" for v, in struct.iter_unpack("<I", firmware)))
    (folder / "oracle.hex").write_text("".join(f"{int.from_bytes(x[:52], 'little'):0104x}\n" for x in records))
    (folder / "geometry.json").write_text(json.dumps(dict(pushes=len(records), words=len(firmware)//4, image_bytes=len(firmware))))


def translated_case(src, out, code):
    """Replace only the NPC code region of a read-only C28 RTL fixture."""
    shutil.copytree(src, out)
    firmware = (src / "npc.bin").read_bytes()
    revised = code.ljust(1024, b"\0") + firmware[1024:]
    manifest = json.loads((src / "case.json").read_text())
    manifest["npc_sha256"] = hashlib.sha256(revised).hexdigest()
    (out / "case.json").write_text(json.dumps(manifest,indent=2)+"\n")
    (out / "npc.bin").write_bytes(revised)
    (out / "npc.elf").write_bytes(elf(revised))
    (out / "npc.hex").write_text("".join(f"{revised[i:i+64][::-1].hex()}\n" for i in range(0, len(revised), 64)))
    rows = (src / "sram_final.hex").read_text().splitlines()
    patched = []
    for line in rows:
        index, original = line.split()
        addr = int(index.removeprefix("@"), 16) * 64
        if addr < len(revised):
            original = revised[addr:addr+64][::-1].hex()
        patched.append(f"{index} {original}")
    (out / "sram_final.hex").write_text("\n".join(patched)+"\n")


def make(c28, out):
    out.mkdir()
    here = Path(__file__).parent
    base = assemble(Path("firmware/gen2_npc/npc.S"), out / "c28.o")
    generic = assemble(here / "npc_generic.S", out / "c29.o")
    source = c28 / "ladder/real-q35-tc-qkv"
    spec = json.loads((source / "case.json").read_text())
    tc = next(x for x in spec["jobs"] if x["queue"] == "TC")
    records = projection(tc)
    for name, code in (("legacy", base), ("generic", generic)):
        for typ, seq in (("empty", []), ("single", records[:1]), ("projection", records)):
            write_probe(out / (name+"-"+typ), image(code, seq), seq)
    prod = compile_hot(records, 3)
    asm = out / "projection_hot.S"
    asm.write_text(prod.asm)
    code = assemble(asm, out / "hot.o")
    write_probe(out / "hot-projection", code, records)
    (out / "hot-static.json").write_text(json.dumps({
        "loop_pushes":prod.loop_pushes, "repetitions":prod.repetitions,
        "loop_instructions":prod.loop_instructions,
        "stage_writes_on_entry":prod.stage_writes_on_entry,
        "changed_words_per_push":prod.changed_words_per_push,
        "code_bytes":len(code), "template_data_loads":0,
    }, indent=2)+"\n")
    asm_reg = out / "reg-only.S"
    asm_reg.write_text(".option norvc\n.option norelax\n.text\n.global _start\n_start:\n"
                       + "    addi x2, x0, 0\n"
                       + "    addi x2, x2, 1\n"*192 + "    ebreak\n")
    reg_code = assemble(asm_reg,out/"reg-only.o")
    write_probe(out/"reg-only",reg_code,[])
    translated_case(source, out / "qkv-generic", generic)


def summarize(out, logs):
    items = []
    for path in sorted(logs.glob("*.log")):
        for line in path.read_text().splitlines():
            if not line.startswith("C29_NPC_PASS"):
                continue
            row = {k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",line)}
            row["probe"] = path.stem
            row["active_cpi"] = row["active_cycles"] / row["insns"]
            if row["pushes"] > 1:
                intervals = row["pushes"] - 1
                row["cycles_per_push"] = row["interval_cycles"] / intervals
                row["insns_per_push"] = row["interval_insns"] / intervals
                row["interval_cpi"] = row["interval_cycles"] / row["interval_insns"]
            items.append(row)
    if not items:
        raise ValueError("no accepted PUSH counters")
    (out / "npc-metrics.json").write_text(json.dumps({
        "mode": "frozen a12_control/NPC/VQ plus P2B dedicated TCM BRAM timing; fixed engine sink",
        "cases": items,
        "hot_static": json.loads((out / "hot-static.json").read_text())
    },indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    cmd=p.add_subparsers(dest="cmd",required=True)
    for mode in ("make","summarize"):
        sub=cmd.add_parser(mode)
        sub.add_argument("out",type=Path)
        sub.add_argument("source",type=Path)
    args=p.parse_args()
    if args.cmd=="make":
        make(args.source,args.out)
    else:
        summarize(args.out,args.source)
