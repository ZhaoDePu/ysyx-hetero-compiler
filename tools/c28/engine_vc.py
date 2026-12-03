"""Build every VC macro launch plus the real C26 Qwen3.5 DeltaNet row."""
import argparse
import ctypes
import gzip
import hashlib
import json
import struct
from collections import defaultdict
from pathlib import Path

from tools.vc_asm import assemble

ZERO = bytes(64)
NAMES = ("dn", "conv", "l2", "rms", "soft", "mla", "rope",
         "swiglu", "gelu", "a8", "p128", "topk", "q16")
PRELOAD = """
@preload_dn
LOOP 1
LOOP 8
LOAD v0 30
ROWSTORE v0 0 0
AGAIN
AGAIN
END
"""


def fixture(text):
    words = iter(text.split())
    rows = []
    while (ident := next(words, None)) is not None:
        count, limit = (int(next(words), 16) for _ in range(2))
        image = lambda: bytes.fromhex(next(words))[::-1]
        preload = [image() for _ in range(8)]
        inp, out = {}, {}
        for slot in range(16):
            for beat in range(limit + 1):
                idx = slot, beat
                inp[idx] = image()
                valid = int(next(words), 16)
                value = image()
                if valid:
                    out[idx] = value
        if len(out) != int(next(words), 16):
            raise ValueError("VC fixture footer does not match expected stores")
        rows.append((int(ident, 16), count, limit, preload, inp, out))
    return rows


def audit(rows, lib):
    dn = rows[0]
    count, preload, inp, out = dn[1], *dn[3:]
    if count != 1:
        raise ValueError("C26 real DN case is not a single token")
    U32 = ctypes.c_uint32
    vector = lambda image: (U32 * (len(image) // 4)).from_buffer_copy(image)
    state = vector(b"".join(preload))
    k, q = (vector(b"".join(inp[slot, beat] for beat in range(8))) for slot in (3, 4))
    alpha, beta, v = (vector(inp[i, 0])[0] for i in range(3))
    result = (U32 * 16)()
    lib.c26_dn.argtypes = [ctypes.c_void_p] * 3 + [U32] * 3 + [ctypes.c_void_p]
    lib.c26_dn.restype = None
    lib.c26_dn(state, k, q, alpha, beta, v, result)
    if bytes(state) != b"".join(out[6, j] for j in range(8)) or bytes(result) != out[5, 0]:
        raise ValueError("fresh C oracle diverges from recorded C26 DN golden")

    ident, count, _, _, inp, out = rows[8]
    if ident != NAMES.index("rope") or count != 1:
        raise ValueError("unexpected C26 real RoPE fixture")
    x, y, t = (vector(inp[i, 0]) for i in range(3))
    u, v = (U32 * 16)(), (U32 * 16)()
    lib.c26_rope.argtypes = [ctypes.c_void_p] * 5
    lib.c26_rope.restype = None
    lib.c26_rope(x, y, t, u, v)
    if bytes(u) != out[3, 0] or bytes(v) != out[4, 0]:
        raise ValueError("fresh C oracle diverges from recorded C26 RoPE golden")



def collect_io(words, pc, count, outer_shift):
    """Walk bounded VC loops and conservatively include the body skipped by SKIPZ."""
    loops, lanes = [], [0, 0]
    reads, writes = set(), set()
    for _ in range(65536):
        insn = words[pc]
        op = insn >> 28
        pc += 1
        if op == 0:
            if loops:
                raise ValueError("invalid VC loop termination")
            return reads, writes
        if op in (1, 2):
            (reads if op == 1 else writes).add((insn & 255, (lanes[0] << outer_shift) + lanes[1]))
        elif op == 5:
            if len(loops) == 2:
                raise ValueError("VC nesting exceeds the RTL stack")
            limit = count if insn & 256 else insn & 255
            if not limit:
                raise ValueError("empty VC loop")
            lanes[len(loops)] = 0
            loops.append((pc, limit))
        elif op == 6:
            depth = len(loops) - 1
            start, limit = loops[-1]
            lanes[depth] += 1
            if lanes[depth] < limit:
                pc = start
            else:
                loops.pop()
                lanes[depth] = 0
    raise ValueError("VC macro did not terminate")


def intervals(addresses, write):
    merged = []
    for addr in sorted(set(addresses)):
        if merged and merged[-1]["start"] + merged[-1]["size"] == addr:
            merged[-1]["size"] += 64
        else:
            merged.append(dict(space="sram", start=addr, size=64, write=write))
    return merged


def case(name, step, macro, count, inp, out, words, entries, real=False):
    base, limit = (0x034000, 0x038000) if macro == "dn" else (0x1C0000, 0x1E0000)
    maxrow = max(i for _, i in set(inp) | set(out))
    slot_shift = max(3, maxrow.bit_length())
    outer_shift = 3
    def address(key):
        slot, row = key
        addr = base + ((slot << slot_shift) + row) * 64
        if row >= 1 << slot_shift or addr + 64 > limit:
            raise ValueError(f"VC job crosses its bank allocation: {name} {key}")
        return addr

    names = ("preload_dn", "dn", "flush") if macro == "dn" else (macro,)
    loaded, written = set(), set()
    jobs = []
    for entry in names:
        work_count = count if entry == macro else 1
        pc = entries[entry]
        r, w = collect_io(words, pc, work_count, outer_shift)
        loaded.update(r)
        written.update(w)
        descriptor = (pc | work_count << 9 | 0xFFFF << 18 | base << 34
                      | slot_shift << 56 | outer_shift << 60)
        jobs.append(dict(name=entry, queue=4, descriptor=hex(descriptor),
                         accesses=intervals((address(i) for i in r), False)
                         + intervals((address(i) for i in w), True),
                         after=[] if not jobs else [jobs[-1]["name"]]))
    if written != set(out):
        raise ValueError(f"VC C gold stores differ from decoded macro stores: {name}: "
                         f"{sorted(written - set(out))} / {sorted(set(out) - written)}")
    output = b"".join(out[i] for i in sorted(out))
    return dict(name=name, step=step, jobs=jobs, ucode=[f"{word:08x}" for word in words],
                sram_init=[(address(i), inp.get(i, ZERO).hex()) for i in sorted(loaded | written)],
                sram_expected=[(address(i), out[i].hex()) for i in sorted(out)],
                provenance=dict(kind="C26 real Qwen3.5-2B W4+zp L0 activation" if real
                                else "independent frozen VC C synthetic macro fixture",
                                bank_group=base >> 19, entries=list(names), work_count=count,
                                output_bytes=len(output), golden_sha256=hashlib.sha256(output).hexdigest()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("fixture", "c26_case", "oracle", "out"):
        parser.add_argument(arg, type=Path)
    a = parser.parse_args()
    lib = ctypes.CDLL(str(a.oracle))
    text = Path("firmware/gen2_npc/vc_wave2b.vcs").read_text() + "\n"
    text += Path("tools/c26/q35_vc.vcs").read_text() + PRELOAD
    binary, entries = assemble(text)
    words = list(struct.unpack(f"<{len(binary) // 4}I", binary))
    (a.out / "vc-ucode.bin").write_bytes(binary)
    (a.out / "vc-entries.json").write_text(json.dumps(entries, indent=2) + "\n")
    synthetic = fixture(a.fixture.read_text())
    real = fixture(gzip.decompress((a.c26_case / "vc_macro.vec.gz").read_bytes()).decode())
    audit(real, lib)
    cases = []
    used = set()
    for ident, count, _, preload, inp, out in synthetic:
        if ident in used:
            continue
        used.add(ident)
        if ident == 0:
            inp.update({(30, j): data for j, data in enumerate(preload)})
        macro = NAMES[ident]
        cases.append(case("vc-" + macro, 4, macro, count, inp, out, words, entries))
    for ident, name in enumerate(("q35_alpha_beta", "q35_conv_silu", "q35_mul")):
        folder = a.c26_case / "extensions" / name
        ram = lambda p: [bytes.fromhex(line)[::-1] for line in p.read_text().splitlines()]
        r, c = (ram(folder / filename) for filename in ("input.hex", "output.hex"))
        src, dst = {}, {}
        for slot, data in enumerate(r):
            src[slot, 0] = data
        for slot in ((4, 5), (8,), (2,))[ident]:
            dst[slot, 0] = c[slot]
        U32Array = ctypes.c_uint32 * (9 * 16)
        independent = U32Array()
        lib.c26_vc_extension.argtypes = [ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
        lib.c26_vc_extension.restype = None
        lib.c26_vc_extension(ident, U32Array.from_buffer_copy(b"".join(r)), independent)
        if bytes(independent) != b"".join(c):
            raise ValueError(f"fresh C oracle differs from saved {name} golden")
        cases.append(case("vc-" + name, 4, name, 1, src, dst, words, entries, True))
    _, count, _, preload, inp, out = real[0]
    inp.update({(30, j): data for j, data in enumerate(preload)})
    cases.append(case("real-q35-vc-dn-row", 5, "dn", count, inp, out, words, entries, True))
    (a.out / "vc.json").write_text(json.dumps(cases, indent=2) + "\n")
    _, count, _, _, inp, out = real[8]
    rope = case("real-q35-vc-fa-rope", 6, "rope", count, inp, out, words, entries, True)
    rope["provenance"]["kind"] = "C26 real Qwen3.5-2B W4+zp L3 FA Q head 0"
    (a.out / "vc-representative.json").write_text(json.dumps([rope], indent=2) + "\n")


if __name__ == "__main__":
    main()
