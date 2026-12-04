"""Order-preserving VC improvements and disjoint DeltaNet ping-pong."""
import argparse
import json
import struct
from pathlib import Path
import shutil

from tools.c34.delta import DN, HEAD_ST, FULL_SCORE
from tools.c34.delta_micro import gather
from tools.c34.layers import asm
from tools.c34.top1 import code, finish
from tools.c37.abi import check_macro
from tools.c37.recipe import Part, extent
from tools.c38.schedule import CACHED_DN, PAIR_CAST, cached_recurrence, decode, desc, encode, word_list
from tools.vc_asm import disassemble

BANKS = (0x40000, DN)
LOCAL_MASK = (1 << 22) - 1
WINDOW = 772
GATHER = 122
CONSTANT_LAYER_BYTES = 1 << 20


def recurrence():
    lines = disassemble(cached_recurrence(), {"before": 0}).splitlines()[1:-1]
    index = lines.index("EXEC v0 v0 s0 s0 0x1 0x0 0x0")
    if lines[index:index+3] != [
        "EXEC v0 v0 s0 s0 0x1 0x0 0x0", "EXEC v1 v1 s3 s0 0x1 0x0 0x0", "EXEC v0 v0 v1 s0 0x0 0x0 0x0",
    ]:
        raise ValueError("unexpected Wave2 update sequence")
    # VC op 2 rounds the product in fp_mul before passing it to fp_add;
    # the original left operand remains the product of old state and alpha.
    lines[index:index+3] = ["EXEC v1 v1 s3 s0 0x1 0x0 0x0", "EXEC v0 v0 s0 v1 2 0 0"]
    anchor = lines.index("LOOP work")
    lines[anchor:anchor] = ["CONST s6 0xbf80", "EXEC s6 s0 s6 s0 1 0 0"]
    anchor = lines.index("EXEC s3 s0 s3 s0 0x1 0x0 0x0")
    if lines[anchor+1] != "EXEC s3 s2 s3 s0 0xb 0x0 0x0":
        raise ValueError("unexpected Wave2 gate sequence")
    # Negating alpha before fp_mul is exact. Adding its signed rounded
    # product to v gives the same round and zero sign as v - alpha*dot.
    lines[anchor:anchor+2] = ["EXEC s3 s6 s3 s2 2 0 0"]
    return asm("ordered_dn", lines)


def patch_window(rom):
    # Inputs here are finite, signed Q16 logits converted by I2F.Q16.
    # Tags are strictly descending with increasing global token IDs.
    old, merge = code()
    a = WINDOW * 4
    end = a + 4*merge
    if rom[a:end] != old[:4*merge]:
        raise ValueError("expected the frozen vocab reduction contract")
    new = asm("vocab_window_ordered", [
        "CONST s0 0xff80", "CONST s1 0",
        "LOOP work", "LOOP 32", "LOAD v0 0",
        "EXEC s2 v0 s0 s0 8 0 0", "EXEC s4 s2 s0 s0 5 0 0",
        "EXEC s5 s4 s0 s0 11 0 0", "SKIPZ s5 5",
        "LOAD v1 1", "EXEC v0 v0 s2 s0 11 0 0",
        "EXEC v1 v1 v0 s0 14 0 0", "EXEC s1 v1 s0 s0 8 0 0",
        "EXEC s0 s2 s0 s0 5 0 0",
        "AGAIN", "AGAIN",
    ] + finish())
    check_macro(new)
    if len(new) > end-a:
        raise ValueError("window overlaps the global merge entry")
    rom[a:end] = new.ljust(end-a, b"\0")
    return rom


def patch_gather(rom, directory, constants, stream):
    # Switch the zero-mask TAIL + IADD to IMAC with one-hot integer lanes.
    # Each result lane receives one scalar bit pattern and 15 zero terms.
    positions = [i for i,r in enumerate(stream)
                 if r.kind==132 and desc(r)&511==GATHER]
    if len(positions)!=1:
        raise ValueError("expected one DeltaNet gather")
    i = positions[0]
    selector, fence = stream[i-2:i]
    d = desc(selector)
    if (selector.kind!=129 or fence.kind!=3 or d>>26 & 31 or
        d>>80 & LOCAL_MASK != DN+FULL_SCORE or extent(d)!=1024):
        raise ValueError("gather selector footprint differs from C38")
    offset = (d & ((1<<26)-1))*64
    if directory[:4]!=b"C31L" or offset+1024>CONSTANT_LAYER_BYTES:
        raise ValueError("invalid C31L constants")
    old = struct.pack("<256I", *(int(i!=j) for i in range(16) for j in range(16)))
    new = struct.pack("<256I", *(int(i==j) for i in range(16) for j in range(16)))
    layers = []
    for layer in range(24):
        entry,kind = struct.unpack_from("<BB",directory,64+16*layer)
        if entry!=layer or kind not in (0,1):
            raise ValueError("C31L layer order")
        if kind==0:
            at = layer*CONSTANT_LAYER_BYTES+offset
            if constants[at:at+1024]!=old:
                raise ValueError("unexpected DeltaNet gather selector bytes")
            constants[at:at+1024] = new
            layers.append(layer)
    if len(layers)!=18:
        raise ValueError("unexpected DeltaNet layer count")
    binary=asm("gather_one_hot", (
        "LOOP work", "EXEC v1 s0 s0 s0 3 0 0", "LOOP 16",
        "LOAD s1 0", "LOAD v0 1", "EXEC v1 s1 v0 v1 4 0 0",
        "AGAIN", "STORE v1 2", "AGAIN"))
    check_macro(binary)
    found=gather()
    at=4*GATHER
    if rom[at:at+len(found)]!=found or len(binary)>len(found):
        raise ValueError("unexpected shared gather PC")
    rom[at:at+len(found)]=binary.ljust(len(found),b"\0")


def local(record, addr):
    if record.kind in (128, 129, 130):
        shift = 80
    elif record.kind == 132:
        shift = 34
    else:
        raise ValueError("expected a TMA or VC descriptor")
    return Part(record.kind, word_list((desc(record) & ~(LOCAL_MASK<<shift)) | (addr<<shift)))


def move_tma(record, bank, slot, *, preload_one_row=False):
    value = desc(record)
    base = DN + slot*HEAD_ST
    if value>>80 & LOCAL_MASK != base:
        raise ValueError("DeltaNet descriptor points outside its original slot")
    if preload_one_row:
        # Gains are loaded once per head, and K is copied into the VC row
        # buffer before the outer loop. Outer-row broadcasts are redundant.
        if value>>114 & 4095 != 127 or value>>126 & 4095 or value>>138 & 0xffffff:
            raise ValueError("expected a read-only broadcast")
        value &= ~((4095<<114) | (LOCAL_MASK<<186))
        record = Part(record.kind, word_list(value))
    return local(record, bank+slot*HEAD_ST)


def pipeline(stream):
    index = [i for i,r in enumerate(stream) if r.kind==132 and desc(r)&511==CACHED_DN]
    if not index:
        return stream
    if len(index)!=16 or index != list(range(index[0],index[0]+16*12,12)):
        raise ValueError("expected all 16 head records with the same shape")
    begin = index[0]-9
    mask, fence = stream[begin:begin+2]
    if (mask.kind, fence.kind)!=(128,1):
        raise ValueError("expected mask upload")
    output = list(stream[:begin])
    # Two 576 KiB regions are live only during this callback. No head
    # starts before its own loads, or reuse begins before old writeback.
    output.extend(move_tma(mask, bank, 8) for bank in BANKS)
    loads, runs, stores = [], [], []
    for h,i in enumerate(index):
        block = stream[i-7:i+5]
        if [r.kind for r in block] != [128,129,128,128,129,129,3,132,16,130,130,4]:
            raise ValueError("unexpected DeltaNet head recipe")
        bank = BANKS[h%2]
        loads.append([move_tma(r,bank,j,preload_one_row=j in (0,1,3))
                      for r,j in zip(block[:6],(0,1,2,3,4,7),strict=True)])
        if desc(block[7])>>34 & LOCAL_MASK != DN:
            raise ValueError("VC descriptor points outside the DN arena")
        runs.append(local(block[7],bank))
        stores.append([move_tma(r,bank,j) for r,j in zip(block[9:11],(6,5),strict=True)])
    output.extend(loads[0])
    output.append(Part(3))
    for h,work in enumerate(runs):
        output.append(work)
        if h+1 < len(runs):
            if h:
                output.append(Part(4))
            output.extend(loads[h+1])
        output.append(Part(16))
        output.extend(stores[h])
        if h+1 < len(runs):
            output.append(Part(3))
    output.append(Part(4))
    return output + stream[index[-1]+5:]


def build(source, out):
    out.mkdir()
    for path in source.iterdir():
        if path.name in {"npc.bin","npc.elf","tcm.json","load.bin","vc.bin","dictionary.bin","case.json"} or path.suffix==".recipe":
            continue
        shutil.copyfile(path, out/path.name)
    dictionary = (source/"dictionary.bin").read_bytes()
    names = ["dn","attn","head","history"]
    streams = [decode(dictionary,(source/(n+".recipe")).read_bytes()) for n in names]
    streams[0] = pipeline(streams[0])
    dictionary, payloads = encode(streams)
    details=json.loads((source/"case.json").read_bytes())
    details.update(recipes=[len(data) for data in payloads],dict_bytes=len(dictionary))
    (out/"case.json").write_text(json.dumps(details,indent=2)+"\n",encoding="utf-8")
    (out/"dictionary.bin").write_bytes(dictionary)
    for n,data in zip(names,payloads,strict=True):
        (out/(n+".recipe")).write_bytes(data)
    rom = patch_window(bytearray((source/"vc.bin").read_bytes()))
    offset = CACHED_DN*4
    code_end = offset+len(cached_recurrence())
    if rom[offset:code_end] != cached_recurrence() or code_end>PAIR_CAST*4:
        raise ValueError("unexpected cached DN macro layout")
    micro = recurrence()
    check_macro(micro)
    rom[offset:code_end] = micro.ljust(code_end-offset, b"\0")
    constants=bytearray((out/"constants.bin").read_bytes())
    patch_gather(rom,(out/"C31L.bin").read_bytes(),constants,streams[0])
    (out/"constants.bin").write_bytes(constants)
    (out/"vc.bin").write_bytes(rom)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.source, args.output)
