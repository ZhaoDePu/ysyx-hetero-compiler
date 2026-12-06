"""Feed long-context C46 CLI output to the web application's WireParser."""
import argparse
from pathlib import Path
from tools.c45.check_wire import events, wire_run


def check(bin_, tokenizer, server):
    for model, ctx, pool in (("0.8B",1024,472113152),("2B",2048,1116254208)):
        prompt=("1 "*90+"你好\n").encode()
        raw=wire_run(bin_,tokenizer,prompt+b"Hello\n/reset\nHello\n/quit\n","--model",model,
                     "--max-ctx",str(ctx),"--max-new-tokens","1024","--plan-mode","dual")
        event=events(raw,server)
        assert len(event["perf"])==len(event["counters"])==len(event["gen3"])==3
        first,second,third=event["gen3"]
        assert all(x["ctx"]==ctx and x["mode"]=="dual" for x in event["gen3"])
        assert 128<first["pos"]<second["pos"] and 0<third["pos"]<first["pos"]
        assert all(x["ddr_high_water"]==pool for x in event["counters"])
        assert all(x["backend"]=="gen3-dual-m1" for x in event["perf"])
        assert "你好！这是 Gen3 离线自检。" in raw.decode("utf-8")
        print(f"PASS WireParser {model} ctx={ctx}, pos {first['pos']} → {second['pos']} → reset → {third['pos']}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for a in ("binary","tokenizer","server"):
        p.add_argument(a,type=Path)
    args=p.parse_args()
    check(args.binary,args.tokenizer,args.server)
