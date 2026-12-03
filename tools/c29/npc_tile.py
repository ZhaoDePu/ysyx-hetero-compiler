"""Make identical frozen-Tile workloads for legacy, generic, and hot NPC code."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess

from firmware.gen2_npc.build import push, tma
from tools.c28.generate import hex_rows, nonzero_ddr
from tools.c28.plan import DDR_BYTES, DEFAULT_DDR, write_image
from tools.c29.npc_bench import assemble, image, projection
from tools.c29.npc_hot import compile_hot

REPEATS = 16
OUT_DDR = 0x20000
A_DDR, CFG_DDR = 0x10000, 0x10200
OUT, ACT, CFG = 0x0C8000, 0x0C0000, 0x0C6000


def rows(start, data):
    if start % 64 or len(data) % 64:
        raise ValueError("unaligned SRAM data")
    return {start+i: data[i:i+64] for i in range(0, len(data), 64)}


def strided_store(n):
    # 192-byte contiguous rows in DDR; TC results occupy the first
    # 192 bytes of each 256-byte SRAM slot.
    return (tma(DEFAULT_DDR, OUT_DDR, OUT, 3)
            | ((n-1) << 114) | (192 << 138) | (256 << 186))


def make(c28, out, golden):
    out.mkdir()
    engine = c28 / "engine/real-q35-tc-qkv"
    ladder = c28 / "ladder/real-q35-tc-qkv"
    wire = bytearray((engine / "tc-wire-input.bin").read_bytes())
    fmt, fold, m, group, *_ = struct.unpack_from("<7I", wire)
    if (fmt, fold, m, group) != (2, 2, 4, 64):
        raise ValueError("unexpected C28 true-weight G64 fixture")
    struct.pack_into("<I", wire, 8, 1)
    (out / "tc-m1-wire.bin").write_bytes(wire)
    subprocess.run([str(golden), str(out / "tc-m1-wire.bin"), str(out / "tc-m1-gold.bin")], check=True)
    gold = (out / "tc-m1-gold.bin").read_bytes()
    if len(gold) != 192 or gold != (engine / "tc-golden.bin").read_bytes()[:192]:
        raise ValueError("M=1 C oracle differs from the first C28 row")
    config, a, b0, b1 = wire[28:220], wire[220:732], wire[732:1756], wire[1756:2780]
    panel = b0 + b0 + b1 + b1
    if len(panel) != 4096:
        raise ValueError("unexpected QKV panel size")
    trace = json.loads((ladder / "case.json").read_text())
    model = next(x for x in trace["jobs"] if x["queue"] == "TC")
    edge_start = [push(1, tma(DEFAULT_DDR, A_DDR, ACT, len(a)//64)),
                  push(1, tma(DEFAULT_DDR, CFG_DDR, CFG, len(config)//64))]
    block = projection(model, REPEATS)
    for i in range(1, len(block), 3):
        block[i:i+2] = [push(3, int.from_bytes(raw[:32],"little"), [(0,1,True),(1,2,False)])
                        for raw in block[i:i+2]]
    edge_end = [push(2, strided_store(REPEATS*2), [(3,1,True)])]
    all_records = [*edge_start, *block, *edge_end]
    start_ddr = bytearray(DDR_BYTES)
    start_ddr[:65536] = panel*REPEATS
    start_ddr[A_DDR:A_DDR+len(a)] = a
    start_ddr[CFG_DDR:CFG_DDR+len(config)] = config
    digest = lambda data: hashlib.sha256(data).hexdigest()
    all_gold = gold*(REPEATS*2)
    end_ddr = bytearray(start_ddr)
    end_ddr[OUT_DDR:OUT_DDR+len(all_gold)] = all_gold
    end_sram = {**rows(0x080000,panel*REPEATS), **rows(ACT,a), **rows(CFG,config)}
    for slot in range(REPEATS*2):
        end_sram.update(rows(OUT+slot*256,gold))

    ucode_hex = (ladder / "vc.hex").read_text()
    n_ucode = len(ucode_hex.split())
    hot = compile_hot(block, 3, before=edge_start, after=edge_end)
    asm = out / "integrated_hot.S"
    asm.write_text(hot.asm)
    kinds = {"legacy":Path("firmware/gen2_npc/npc.S"),
             "generic":Path(__file__).with_name("npc_generic.S"), "hot":asm}
    summary = dict(tc_jobs=REPEATS*2, jobs=len(all_records), m=1, g=64,
                   bytes_checked_output=len(all_gold), output_sha256=digest(all_gold),
                   all_ddr_expected_sha256=digest(end_ddr), tma_bytes_read=65536+len(a)+len(config),
                   tma_bytes_written=len(all_gold), images={})
    for kind, src in kinds.items():
        code = assemble(src, out/(kind+".o"))
        flat = code if kind=="hot" else image(code,all_records)
        flat = flat.ljust(((len(flat)+63)//64)*64,b"\0")
        path = out/kind
        path.mkdir()
        write_image(path,flat)
        hex_rows(path/"ddr_init.hex",nonzero_ddr(start_ddr))
        hex_rows(path/"ddr_final.hex",nonzero_ddr(end_ddr))
        hex_rows(path/"sram_final.hex",{**rows(0,flat), **end_sram}.items())
        (path/"vc.hex").write_text(ucode_hex)
        (path/"dims.txt").write_text(f"{len(flat)//64} {n_ucode} {summary['tma_bytes_read']//64} {len(all_gold)//64}\n")
        summary["images"][kind] = dict(bytes=len(flat), rv32e_code_bytes=len(code), sha256=digest(flat))
    (out/"integrated.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("c28","out","golden"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    make(a.c28,a.out,a.golden)
