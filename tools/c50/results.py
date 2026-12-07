"""Validate and summarize C50's frozen-RTL logs against the C49 KV bytes."""
import argparse
import csv
import hashlib
from pathlib import Path
import re


MODELS = ("0.8B", "2B")
POSITIONS = (0, 318, 1138, 2047)


def extract(log):
    s = log.read_text()
    assert "ERROR_CODE=0 protocol_errors=0" in s, log
    jobs = re.findall(r"^PASS C44_TILE cycles=(\d+) hidden_bytes=(\d+) "
                      r"shadow_bytes=(\d+) AW=(\d+) B=(\d+)",s,re.M)
    stats = re.findall(r"^P6_HISTORY commands=(\d+) bytes=(\d+)",s,re.M)
    assert len(jobs)==len(stats)==1, log
    cycles,hidden,shadow,aw,b = map(int,jobs[0])
    reqs,hist = map(int,stats[0])
    assert shadow==1088 and aw==b, log
    return (cycles,hidden,shadow,reqs,hist),s


def collect(scratch,baseline,out):
    with baseline.open() as f:
        old = {(row["model"],int(row["pos"])):row for row in csv.DictReader(f)}
    with (out/"rtl-cycle-ledger.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(("model","pos","kind","cycles","ms_at_166_665_mhz",
                    "hidden_bytes","kv_write_bytes","history_cmds","history_bytes",
                    "kv_sha256","c49_short_cycles"))
        for model in MODELS:
            for pos in POSITIONS:
                for kind in ("l3","repair"):
                    result,s=extract(scratch/"reg"/f"{kind}-{model}-{pos}.log")
                    cycles,hidden,shadow,reqs,hist=result
                    if kind=="repair":
                        assert "PASS P6_KV_PUBLISH" in s and (reqs,hist)==(0,0)
                        words=(scratch/"repair"/model/"native"/f"repair-pos{pos}"/"write-beats.hex").read_text()
                        rec=b"".join(bytes.fromhex(w)[::-1] for w in words.splitlines())
                        sha=hashlib.sha256(rec).hexdigest()
                        ref=old[model,pos]
                        assert len(rec)==1088 and sha==ref["kv_sha256"]
                        previous=ref["short_cycles"]
                        hidden=0  # Repair has no activation output.
                    else:
                        assert (reqs,hist)==(bool(pos),1088*pos)
                        previous=sha=""
                    w.writerow([model,pos,kind,cycles,f"{cycles/166665:.6f}",hidden,shadow,reqs,hist,sha,previous])
    with (out/"repair-methods-pos2047.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["model","p5m2_short_cycles","p6a_short_cycles","p6a_native_cycles","p6a_native_history_bytes"])
        for model in MODELS:
            short,_=extract(scratch/"reg"/f"p6-short-control-{model}.log")
            native,_=extract(scratch/"reg"/f"repair-{model}-2047.log")
            assert short[3:]==(1,1088) and native[3:]==(0,0)
            equal = [(scratch/"repair"/model/mode/"repair-pos2047"/"write-beats.hex").read_bytes()
                     for mode in ("short","native")]
            assert equal[0]==equal[1]
            w.writerow([model,old[model,2047]["short_cycles"],short[0],native[0],0])
    with (out/"runtime-switch.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["model","pos","m","committed","history","kv_bytes","hidden_bytes","cycles"])
        for model in MODELS:
            s=(scratch/"reg"/f"mixed-{model}.log").read_text()
            rows=re.findall(r"^PASS C50_MIXED pos=(\d+) m=(\d+) committed=(\d+) history=(\d+) "
                            r"kv_bytes=(\d+) hidden_bytes=(\d+) cycles=(\d+)",s,re.M)
            assert [(int(pos),int(m),int(p)) for pos,m,p,*_ in rows]==[(0,2,1),(1,1,1),(2,2,2)] and \
                "PASS C50_MIXED_NO_RESET" in s
            w.writerows([model,*row] for row in rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scratch",type=Path)
    p.add_argument("baseline",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    collect(a.scratch,a.baseline,a.output)
