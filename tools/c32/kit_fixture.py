
"""Stage one validated online G64 fixture for the explicit P2C loader."""
import argparse
from pathlib import Path
import json
import shutil

from tools.c30.loader_ladder import digest, read_case


def install(case,metrics,out,override_sc):
    m=json.loads((case/"case.json").read_bytes())
    r=json.loads(metrics.read_bytes())
    if (r["ddr_diff_bytes"] or r["status"] != "PASS" or r["starts"] != 1
            or r["sc_cycles"] <= 0 or not 0 < r["last_b_cycle"] < r["cycles"]):
        raise ValueError("missing single-START SC boundary evidence")
    expected=case/"ddr_expected.bin"
    if digest(expected.read_bytes())!=m["golden_sha256"] or expected.stat().st_size!=r["golden_bytes"]:
        raise ValueError("hardware result does not match expected fixture")
    out.mkdir(parents=True,exist_ok=False)
    names=("npc.bin","vc.bin","sc.bin","ddr_init.bin","ddr_expected.bin")
    for n in names:
        shutil.copyfile(override_sc if n=="sc.bin" and override_sc else case/n,out/n)
    hashes={n.removesuffix(".bin")+"_sha256":digest((out/n).read_bytes()) for n in names}
    size=max(m["output_offset"]+expected.stat().st_size,(case/"ddr_init.bin").stat().st_size)
    meta=dict(c30_step=5,scope=m["geometry"],ddr_aperture_bytes=(size+63)&~63,
              ddr_output_offset=m["output_offset"],ddr_read_bytes=r["ddr_read_bytes"],
              ddr_write_bytes=r["ddr_write_bytes"],**hashes)
    (out/"case.json").write_text(json.dumps(meta,indent=2)+"\n")
    read_case(out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("case","metrics","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--sc",type=Path)
    a=p.parse_args()
    install(a.case,a.metrics,a.out,a.sc)


if __name__=="__main__":
    main()
