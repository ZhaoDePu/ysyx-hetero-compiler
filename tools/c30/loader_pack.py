"""Build the six-rung P2C loader bundle from existing verified case inputs."""
import argparse
import json
from pathlib import Path
import shutil

from tools.c30.loader_ladder import digest, read_case, sram_file

C28_FILES = ("case.json", "ddr_input.bin", "ddr_golden.bin", "npc.bin", "vc.bin")


def install(source, target, names, link=False):
    target.mkdir()
    for name in names:
        if link:
            # Keep only one copy of large real-checkpoint artifacts on the archive filesystem.
            (target / name).hardlink_to(source / name)
        else:
            shutil.copyfile(source / name, target / name)


def projection_case(source, target):
    names = ("npc.bin", "vc.bin", "ddr_init.bin", "ddr_expected.bin")
    meta = json.loads((source / "case.json").read_text())
    if meta["ddr_base"] != 0x800000000 or meta["input_offset"] != 0 or not meta["full_qkv"]:
        raise ValueError("unsupported projection artifact")
    install(source, target, names, link=True)
    checksums = {name.removesuffix(".bin") + "_sha256": digest((target / name).read_bytes()) for name in names}
    offset, out = meta["output_offset"], meta["output_bytes"]
    aperture = max(meta["ddr_input_bytes"], offset + out)
    if (target / "ddr_expected.bin").stat().st_size != out or checksums["ddr_expected_sha256"] != meta["golden_sha256"]:
        raise ValueError("projection golden extent or hash changed")
    read = meta["groups"] * meta["group"] * 8 + meta["tiles"] * meta["window_dma_bytes"]
    payload = {
        "c30_step": 5, "scope": "full L0 QKV TC output; isolated fixture",
        "model": meta["model"], "format": meta["format"],
        "ddr_aperture_bytes": (aperture + 63) & ~63, "ddr_output_offset": offset,
        "ddr_read_bytes": read, "ddr_write_bytes": out,
        "source_checkpoint_initial_sha256": meta["source_checkpoint_initial_sha256"],
        **checksums,
    }
    (target / "case.json").write_text(json.dumps(payload, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--c28", required=True, type=Path)
    p.add_argument("--projection", required=True, type=Path)
    p.add_argument("--mailbox", required=True, type=Path)
    a = p.parse_args()
    a.out.mkdir()
    for case in sorted(a.c28.iterdir()):
        if (case / "case.json").exists():
            install(case, a.out / case.name, C28_FILES)
    for case in sorted(a.projection.iterdir()):
        if (case / "case.json").exists():
            projection_case(case, a.out / ("dense-qkv-" + case.name))
    install(a.mailbox, a.out / "mailbox-local", ("case.json", "npc.bin", "vc.bin", "ddr_init.bin", "ddr_expected.bin"))
    for case in sorted(a.out.iterdir()):
        m, _, _, _ = read_case(case)
        sram_file(case, m)


if __name__ == "__main__":
    main()
