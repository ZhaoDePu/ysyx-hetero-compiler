"""Stage only observed zero-SC P2C case binaries for the existing loader."""
import argparse
import json
from pathlib import Path
import shutil

from tools.c30.loader_ladder import digest, read_case


def install(source, out):
    spec = json.loads((source/"case.json").read_bytes())
    replay = json.loads((source/"p2c.json").read_bytes())
    if (replay["status"] != "PASS" or replay["ddr_diff_bytes"] != 0 or replay["sc_cycles"] != 0
            or replay["starts"] != 1 or not 0 < replay["last_b_cycle"] < replay["cycles"]
            or (source/"sc.bin").exists()):
        raise ValueError("case lacks complete zero-SC segment RTL evidence")
    expected = source/"ddr_expected.bin"
    if (digest(expected.read_bytes()) != spec["golden_sha256"]
            or expected.stat().st_size != replay["golden_bytes"]
            or (source/"observed.bin").read_bytes() != expected.read_bytes()):
        raise ValueError("case bytes do not match actual RTL output")
    out.mkdir(parents=True, exist_ok=False)
    for name in ("npc", "vc", "ddr_init", "ddr_expected"):
        shutil.copyfile(source/f"{name}.bin", out/f"{name}.bin")
    span = (max(expected.stat().st_size+spec["out"], (source/"ddr_init.bin").stat().st_size)+63)&~63
    info = dict(c30_step=5, scope=spec.get("scope", source.name), c33_zero_sc=True,
                ddr_aperture_bytes=span, ddr_output_offset=spec["out"],
                ddr_read_bytes=replay["ddr_read_bytes"], ddr_write_bytes=replay["ddr_write_bytes"],
                measured_p2c_cycles=replay["cycles"], board_full_model_ready=False)
    for name in ("npc", "vc", "ddr_init", "ddr_expected"):
        info[name+"_sha256"] = digest((out/f"{name}.bin").read_bytes())
    (out/"case.json").write_text(json.dumps(info, indent=2)+"\n")
    read_case(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    install(a.source, a.out)


if __name__ == "__main__":
    main()
