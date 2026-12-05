"""Validate streaming with the web app's actual WireParser and telemetry regexes."""
import argparse
import ast
import codecs
from pathlib import Path
import re
import subprocess


def parser(path):
    source = ast.parse(path.read_text(encoding="utf-8"))
    names = {"WireParser","parse_perf","parse_counters","parse_gen3_perf",
             "PERF","COUNTERS","COUNTER_NAMES","GEN3_NUMBERS","GEN3_PERF"}
    source.body = [n for n in source.body if getattr(n,"name",None) in names or
                   isinstance(n,ast.Assign) and any(getattr(t,"id",None) in names for t in n.targets)]
    ns = {"re":re,"codecs":codecs}
    exec(compile(source,str(path),"exec"),ns)
    return ns["WireParser"]("c45-test")


def wire_run(bin_, tokenizer, script, *args):
    job=subprocess.run([bin_,"--mock","--tokenizer",tokenizer,*args],input=script,
                       capture_output=True,check=True,timeout=15)
    assert job.stderr==b"",job.stderr
    return job.stdout


def events(data, server):
    wire=parser(server)
    result={}
    for byte in data:
        for name,item in wire.feed(bytes([byte])):
            result.setdefault(name,[]).append(item)
    for name,item in wire.feed(b"",final=True):
        result.setdefault(name,[]).append(item)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("binary","tokenizer","server"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    raw=wire_run(a.binary,a.tokenizer,b"Hello\n\xff\nHello\n/reset\nHello\n/quit\n")
    event=events(raw,a.server)
    assert b"Invalid UTF-8 input rejected\n" in raw
    assert raw.endswith(b"user> ")
    assert len(event["prompt"])==6
    assert len(event["perf"])==len(event["counters"])==len(event["gen3"])==3
    first,second,third=event["gen3"]
    assert 0<first["pos"]<second["pos"]<=128 and first["pos"]==third["pos"]
    for metrics in event["gen3"]:
        assert metrics["wall"]==metrics["axi_b"]//2400*6536461
        assert metrics["tc"]==metrics["axi_b"]//2400*2319330
    assert first["wall"]==third["wall"] and second["wall"]-first["wall"]==6536461
    assert all(x["error"]==0 for x in event["counters"])
    raw=wire_run(a.binary,a.tokenizer,("1"*109+"你好\n"+"你好\n"*2+"/reset\n早上好\n/quit\n").encode(),
                 "--max-new-tokens","128","--plan-mode","dual","--think","on")
    event=events(raw,a.server)
    assert b"Context full" in raw and all(x["pos"]<=128 and x["ctx"]==128 for x in event["gen3"])
    assert any(x["pos"]==128 for x in event["gen3"]) and event["gen3"][-1]["pos"]<128
    assert all(x["backend"]=="gen3-dual-m1" for x in event["perf"])
    assert "你好！这是 Gen3 离线自检。" in raw.decode("utf-8")
    raw=wire_run(a.binary,a.tokenizer,b"a"*16385+b"\nHi\n/quit\n")
    assert b"Input too long" in raw and len(events(raw,a.server)["perf"])==2
    print("PASS actual WireParser (one-byte transport), 3 telemetry lines, per-turn counters, reset/quit, invalid UTF-8 and capacity")


if __name__=="__main__":
    main()
