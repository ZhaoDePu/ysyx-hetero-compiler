"""Exercise native TC packed tiles from each selected real calibrated image."""
import argparse
import json
from pathlib import Path

from tools.c25.real_tile_fixture import make
from tools.c25.stage_tile import read_tile
from tools.gen2_pack import FORMATS


def sample(pack,out):
    ledger=json.loads(pack.with_suffix(".json").read_text())
    if pack.stat().st_size>880_000_000:
        raise ValueError("calibrated image exceeds 880 MB")
    for name, record in ledger["matrices"].items():
        if name!="embedding/lm_head" and int(name.split(".")[0]) not in (0,12,27):
            continue
        fmt=FORMATS.index(record["wire"])
        group=min(7,record["columns"]//record["group"]-1)
        start=(record["rows"]//2)//16*16
        tile=read_tile(pack,record,fmt,group,start,2,4)
        case=out/(name.replace("/", "-"))
        case.mkdir(parents=True,exist_ok=True)
        for field in ("panels","scales","zeros"):
            (case/f"{field}.bin").write_bytes(tile[field])
        (case/"format.json").write_text(json.dumps(dict(
            weight_sha256=ledger["sha256"], tensor=name, **tile["metadata"]),indent=2)+"\n")
        make(case)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    sample(a.weights,a.out)
