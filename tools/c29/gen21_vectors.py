"""Independent arbitrary-precision generator of pinned Gen2.1 check vectors."""
import argparse
import json
from pathlib import Path
from random import Random

S=(1<<47)-1


def mac(a,d,m,shift,p,sticky):
    prod=d*(16384 if p else m)
    sign=-1 if prod<0 else 1
    mag=abs(prod)
    if shift:
        if shift>0:
            mag=(mag+(1<<(shift-1)))>>shift
        else:
            mag<<=-shift
    if mag>(1<<48)-(sign>0):
        return (-S-1 if sign<0 else S),1
    unbounded=a+mag*sign
    bounded=min(max(unbounded,-S-1),S)
    return bounded,int(sticky or bounded!=unbounded)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("out",type=Path)
    p=a.parse_args().out
    p.mkdir(parents=True,exist_ok=True)
    rng=Random(0xC29)
    tpl=[(S-2,1,1,-4,0,0),(S,-1,1,-4,0,1),(-S+1,-1,1,-5,0,0),
         (-S-1,1,1,-5,0,1),(-1,1,1,-47,0,0),(-1,1,1,-50,0,0),
         (1,-1,1,-47,0,0),(1,-1,1,-51,0,0),(0,-3,1,1,0,0)]
    for i in range(2048):
        acc=rng.choice((rng.randint(-S-1,S),S,-S-1,0))
        tpl.append((acc,rng.randint(-(1<<22),(1<<22)-1),rng.randint(-32767,32767),
                    rng.randrange(-86,95),rng.randrange(2),rng.randrange(2)))
    out=[]
    for a in tpl:
        expected=mac(*a)
        out.append(" ".join(map(str,(*a,*expected))))
    p.joinpath("scalemac.txt").write_text("\n".join(out)+"\n")
    p.joinpath("mmio.json").write_text(json.dumps(dict(start_epoch=5,actions=[
        ["offer",4,18,-1],["offer",5,19,1],["offer",5,20,0],["ack_epoch",4],
        ["ack_seq",1,-1],["ack_epoch",5],["ack_seq",1,0],["offer",5,20,1],
        ["ack_epoch",5],["ack_seq",1,-1],["ack_epoch",5],["ack_seq",2,0]],expected_last_seq=2),indent=2)+"\n")


if __name__=="__main__":
    main()
