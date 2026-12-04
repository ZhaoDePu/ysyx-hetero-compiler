"""Export native C36 stages without software or RTL oracle outputs."""
import argparse
from pathlib import Path
import shutil
import struct


def clone(source, target):
    plan = (source/"plan.bin").read_bytes()
    magic, _, peak, _, hidden, _, steps, _, _, _ = struct.unpack("<10I", plan)
    if (magic, hidden) != (0x50363343,4096) or peak > 496*(1<<20) or not 1<=steps<=128:
        raise ValueError("expected a low-pool C36P stage plan")
    target.mkdir()
    for name in ("plan.bin", "C31L.bin"):
        shutil.copyfile(source/name,target/name)
    nstages=0
    maximum=[0,0]
    for pos in range(steps):
        relative=Path(f"token{pos:03d}")
        folders=sorted(p for p in (source/relative).iterdir() if p.is_dir())
        layer_ids={p.name for p in folders}
        if not {f"{i:02d}" for i in range(25)}<=layer_ids:
            raise ValueError(f"{relative} lacks a stage")
        for stage in folders:
            layer=stage.name.partition("-")[0]
            meta=struct.unpack("<23I",(stage/"meta.bin").read_bytes())
            npc=(stage/"npc.bin").stat().st_size
            vc=(stage/"vc.bin").stat().st_size
            if (not 1088 <= npc <= 16384 or not 4 <= vc <= 2048 or (npc | vc)&3
                or meta[0]!=int(layer) or meta[21] or meta[22]):
                raise ValueError(f"{stage} exceeds stage capacity or uses SC/NET")
            dest=target/relative/stage.name
            dest.mkdir(parents=True)
            files=["npc.bin", "vc.bin", "meta.bin", "static.bin"]
            if "-" in stage.name:
                files.append("view.bin")
            for name in files:
                shutil.copyfile(stage/name,dest/name)
            nstages+=1
            maximum=[max(maximum[0],npc),max(maximum[1],vc)]
    print(f"{steps} positions, {nstages} stages, {peak} B pool, "
          f"max TCM {maximum[0]} B, max VC {maximum[1]} B")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("target",type=Path)
    args=parser.parse_args()
    clone(args.source,args.target)


if __name__=="__main__":
    main()
