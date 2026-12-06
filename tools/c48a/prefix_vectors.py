"""Directed wire fixtures for P5-M2 prefix checkpoints and fault isolation."""
import argparse
import json
from pathlib import Path
import struct


def build(out):
    cases=[]

    def add(label, cap, initial, events):
        cases.append(dict(label=label, cap=cap, initial=initial, events=events))

    # Each event specifies op/cookie/operands and expected result/visible tuple/phase.
    initial=(0,127,17,0)
    for m in (2,3,4):
        for prefix in range(1,m+1):
            b=1
            ck=65536
            init=(0,2048-m,17,0) if prefix==m else initial
            v=(0,*init[1:])

            def row(op,a=0,x=0,result=0,phase=1,c=ck,visible=v):
                return (op,c,a,x,result,*visible,phase)
            add(f"m{m}-keep-{prefix}",m,init,[
                row(1,m,b),
                row(4,198,result=3),
                row(5,prefix,result=3),
                row(7,result=3),
                *(row(2,i) for i in reversed(range(m))),
                row(4,198,200,phase=2),
                row(8,result=3,phase=2),
                row(5,0,198,result=1,phase=2),
                row(5,prefix,198+prefix,result=1,phase=2),
                row(5,prefix,197+prefix,result=2,phase=2,c=ck-1),
                row(5,prefix,197+prefix,phase=0,visible=(b+prefix-1,init[1]+prefix,197+prefix,1)),
                row(5,prefix,197+prefix,result=3,phase=0,visible=(b+prefix-1,init[1]+prefix,197+prefix,1)),
            ])

    def records(label, items, init=initial, cap=4):
        add(label,cap,init,[(*op,*init,phase) for op,phase in items])

    records("late-B-after-cancel",[
        ((1,1,2,1,0),1),((2,1,0,0,0),1),((6,1,0,0,0),4),((7,1,0,0,3),4),
        ((2,0,1,0,2),4),((2,1,1,0,0),4),((7,1,0,0,0),0),((1,1,2,1,1),0),
        ((1,2,2,1,0),1),((2,1,0,0,2),1),((2,2,0,0,0),1),((2,2,1,0,0),1),
        ((4,2,401,0,0),2),((6,2,0,0,0),4),((7,2,0,0,0),0),
    ])
    records("shadow-SLVERR",[
        ((1,7,4,1,0),1),((2,7,0,0,0),1),((3,7,2,0,0),3),((2,7,1,0,0),3),
        ((4,7,401,0,4),3),((5,7,1,401,4),3),((6,7,0,0,0),4),((2,7,3,0,0),4),
        ((7,7,0,0,0),0),((8,0,0,0,0),0),
    ])
    records("unsupported-m-and-context-overflow",[
        ((1,1,3,1,1),0),((1,1,2,1,1),0),((1,1,1,1,1),0),((8,0,0,0,0),0),
    ],init=(0,2047,17,0),cap=2)
    out.mkdir()
    with (out/"prefix-events.bin").open("wb") as f:
        f.write(struct.pack("<4sII",b"PFX1",1,len(cases)))
        for c in cases:
            f.write(struct.pack("<6I",*c["initial"],c["cap"],len(c["events"])))
            for e in c["events"]:
                f.write(struct.pack("<10I",*e))
    (out/"prefix-events.json").write_text(json.dumps(cases,indent=2)+"\n",encoding="utf-8")
    return len(cases),sum(len(c["events"]) for c in cases)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path)
    print(build(p.parse_args().destination))
