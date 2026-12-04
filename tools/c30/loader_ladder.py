"""Check or replay P2C board packages. Listing and verification use no devices."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from tools.c28.board_ladder import load_case as load_c28

CLOCKS = ("145", "149.976", "150", "166.665", "200")
STEPS = (
    ("mmio-irq", "ABI、START、IRQ、epoch", "step1-mmio-start-irq"),
    ("tma", "64 KiB DDR↔SRAM、最后 B 后 IRQ", "step2-64k-roundtrip"),
    ("tc", "旧编码的五种 TC 模式", "tc-w4zp"),
    ("vc", "VC 规约和 DeltaNet 状态", "vc-dn"),
    ("dense-qkv", "真权重完整 Gen2.1 L0 QKV", None),
    ("loop", "NPC 本地邮箱微链或 PS 四窗接力", None),
)


def digest(data):
    return sha256(data).hexdigest()


def rung(meta, name):
    step = meta.get("c30_step")
    if step is not None:
        if type(step) is not int or not 1 <= step <= 6:
            raise ValueError("invalid C30 step")
        return step
    for prefix, step in (("step1", 1), ("step2", 2), ("tc-", 3), ("vc-", 4)):
        if name.startswith(prefix):
            return step
    if name in ("real-q35-tc-qkv", "real-q35-vc-dn-row"):
        return 5
    return 6


def plan_json():
    return tuple(json.dumps({"step": i, "name": name, "coverage": coverage,
                             "c28_reference": link, "profile": "p2c" if i >= 5 else "auto"})
                 for i, (name, coverage, link) in enumerate(STEPS, 1))


def sram_file(case, meta):
    path = case / "sram.bin"
    if "sram_sha256" not in meta:
        if path.exists():
            raise ValueError("undeclared SRAM preload")
        return None
    data = path.read_bytes()
    if digest(data) != meta["sram_sha256"]:
        raise ValueError("SRAM preload SHA-256 mismatch")
    if len(data) % 68 or len(data) > 68 * 32768:
        raise ValueError("bad SRAM record length")
    seen = set()
    for i in range(0, len(data), 68):
        addr = int.from_bytes(data[i:i+4], "little")
        if addr & 63 or addr >= 2097152 or addr in seen:
            raise ValueError("invalid or duplicate SRAM line")
        seen.add(addr)
    return path


def verify_digest(path, want):
    payload = path.read_bytes()
    if digest(payload) != want:
        raise ValueError(f"{path.name} SHA-256 mismatch")
    return payload


def read_case(case):
    meta = json.loads((case / "case.json").read_text(encoding="utf-8"))
    if "c30_step" not in meta:
        if (case / "sc.bin").exists() or "sc_sha256" in meta:
            raise ValueError("SC microcode requires an explicit P2C case")
        meta, src = load_c28(case)
        read = sum(x["size"] for j in meta["jobs"] for x in j["accesses"]
                   if x["space"] == "ddr" and not x["write"])
        write = sum(x["size"] for j in meta["jobs"] for x in j["accesses"]
                    if x["space"] == "ddr" and x["write"])
        return meta, src, read, write
    src = verify_digest(case / "ddr_init.bin", meta["ddr_init_sha256"])
    out = verify_digest(case / "ddr_expected.bin", meta["ddr_expected_sha256"])
    npc = verify_digest(case / "npc.bin", meta["npc_sha256"])
    vc = verify_digest(case / "vc.bin", meta["vc_sha256"])
    sc = case / "sc.bin"
    if "sc_sha256" in meta:
        sc_bytes = verify_digest(sc, meta["sc_sha256"])
        if not 0 < len(sc_bytes) <= 2048 or len(sc_bytes)&3:
            raise ValueError("invalid SC microcode extent")
    elif sc.exists():
        raise ValueError("undeclared SC microcode")
    size = meta["ddr_aperture_bytes"]
    off = meta["ddr_output_offset"]
    if ((len(npc) | len(vc)) & 3 or not 0 < len(npc) <= 16384 or not 0 < len(vc) <= 2048):
        raise ValueError("invalid firmware extents")
    if (type(size) is not int or type(off) is not int or not 0 < size <= 64*1024*1024 or
            size & 63 or off < 0 or off & 63 or len(src) > size or len(out) > size-off):
        raise ValueError("bad DDR geometry")
    if not out and meta.get("expect") != "irq-only":
        raise ValueError("an empty DDR oracle needs an explicit IRQ-only scope")
    if any(type(meta[k]) is not int or meta[k] < 0 for k in ("ddr_read_bytes", "ddr_write_bytes")):
        raise ValueError("invalid DDR traffic counters")
    return meta, src, meta["ddr_read_bytes"], meta["ddr_write_bytes"]


def check_result(case, meta, data):
    if len(data) != meta["ddr_aperture_bytes"]:
        raise ValueError("short DDR dump")
    if "c30_step" in meta:
        path = case / "ddr_expected.bin"
        n = path.stat().st_size
        off = meta["ddr_output_offset"]
        if digest(data[off:off+n]) != meta["ddr_expected_sha256"]:
            raise ValueError("DDR output mismatch")
        reference = bytearray(meta["ddr_aperture_bytes"])
        source = (case / "ddr_init.bin").read_bytes()
        reference[:len(source)] = source
        reference[off:off+n] = path.read_bytes()
        if data != reference:
            raise ValueError("unexpected write outside declared DDR output")
    else:
        if digest(data) != meta["ddr_final_sha256"]:
            raise ValueError("DDR aperture mismatch")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, nargs="?")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--case")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--loader", type=Path)
    p.add_argument("--profile", choices=("auto", "p2b", "p2c"), default="auto")
    p.add_argument("--clock-mhz", choices=CLOCKS)
    p.add_argument("--mmio-device")
    p.add_argument("--mmio-offset", default="0")
    p.add_argument("--ddr-device")
    p.add_argument("--ddr-offset")
    p.add_argument("--out", type=Path)
    p.add_argument("--serial", action="store_true")
    a = p.parse_args()
    if a.plan:
        print("\n".join(plan_json()))
        return
    if not a.directory:
        p.error("case directory is required")
    if a.execute and not all((a.loader, a.mmio_device, a.ddr_device, a.ddr_offset, a.out, a.clock_mhz)):
        p.error("hardware execution requires explicit mappings, output, loader, and bitstream clock")
    if a.case and not re.fullmatch(r"[a-zA-Z0-9_.-]+", a.case):
        p.error("invalid case name")
    paths = sorted(v for v in a.directory.iterdir() if (v / "case.json").exists()
                   and (not a.case or v.name == a.case))
    if not paths:
        p.error("no matching case")
    checked = []
    for case in paths:
        meta, src, read, write = read_case(case)
        bank = sram_file(case, meta)
        checked.append((rung(meta, case.name), case, meta, src, read, write, bank))
    if a.execute:
        a.out.mkdir()
    for step, case, meta, src, read, write, bank in sorted(checked):
        required = "p2c" if "c30_step" in meta else a.profile
        result = {"case": case.name, "step": step, "required_profile": required,
                  "package_verified": True, "executed": a.execute}
        if a.execute:
            if required=="p2c" and a.profile=="p2b":
                p.error("a C30 Gen2.1 package requires P2C")
            initial = a.out / f"{case.name}.init.bin"
            dump = a.out / f"{case.name}.dump.bin"
            initial.write_bytes(src)
            args = [str(a.loader.resolve()), "--case", required, a.clock_mhz,
                    a.mmio_device, a.mmio_offset, a.ddr_device, a.ddr_offset,
                    str(meta["ddr_aperture_bytes"]), str(initial), str(case / "npc.bin"),
                    str(case / "vc.bin"), str(bank) if bank else "-", str(dump),
                    str(int(a.serial)), str(read), str(write)]
            if "sc_sha256" in meta:
                args[1]="--case-sc"
                args.append(str(case / "sc.bin"))
            result.update(json.loads(subprocess.check_output(args)))
            check_result(case, meta, dump.read_bytes())
            result["ddr_golden"] = True
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
