
"""Install proven P2C isolated cases for the compatible C30 loader."""
import argparse
import json
from pathlib import Path
import shutil

from tools.c30.loader_ladder import digest, read_case


def install_case(source, result_path, target, step):
    m=json.loads((source/"case.json").read_bytes())
    evidence=json.loads(result_path.read_bytes())
    names=("npc.bin","vc.bin","ddr_init.bin","ddr_expected.bin")
    hashes={n.removesuffix(".bin")+"_sha256":digest((source/n).read_bytes()) for n in names}
    expected=m.get("output_sha256",m.get("golden_sha256"))
    if hashes["ddr_expected_sha256"]!=expected or evidence["status"]!="PASS" or evidence["ddr_diff_bytes"]:
        raise ValueError("unverified board fixture")
    if evidence["starts"]!=1 or evidence["last_b_cycle"]>=evidence["cycles"]:
        raise ValueError("no safe single-START, last-B evidence")
    target.mkdir()
    for n in names:
        shutil.copyfile(source/n,target/n)
    out=m["output_offset"]
    size=(source/"ddr_expected.bin").stat().st_size
    aperture=max(out+size,(source/"ddr_init.bin").stat().st_size)
    info=dict(c30_step=step,scope="Gen2.1 isolated RTL fixture",
              ddr_aperture_bytes=aperture,ddr_output_offset=out,
              ddr_read_bytes=evidence["ddr_read_bytes"],ddr_write_bytes=size,
              source_checkpoint_initial_sha256=m["source_activation_npz_sha256"]
                if "source_activation_npz_sha256" in m else m["source_activation_sha256"],
              **hashes)
    (target/"case.json").write_text(json.dumps(info,indent=2)+"\n")
    read_case(target)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","result","target"):
        p.add_argument(name,type=Path)
    p.add_argument("--step",type=int,choices=(4,5),required=True)
    a=p.parse_args()
    install_case(a.source,a.result,a.target,a.step)


if __name__=="__main__":
    main()
