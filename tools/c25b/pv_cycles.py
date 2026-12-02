"""Block-128 split-PV timing derived from Stage 0 traces; native and fast-port scenarios."""
import math
from pathlib import Path
import re

COLS = 32
HEADS_PER_KV = 6
BLOCK = 128


def timings(log):
    rows = {}
    pattern = re.compile(r"rows=(\d+) G=(\d+) F=(\d+) first=\d+ low_to_first=\d+ total=(\d+)")
    for line in Path(log).read_text().splitlines():
        match = pattern.search(line)
        if match:
            r, g, f, cycles = map(int, match.groups())
            rows[r, g, f] = cycles
    if any((r,g,f) not in rows for r in (1,4,8) for g in (32,64,128) for f in (1,2)):
        raise ValueError("expected full Stage 0 F/M/G grid")
    return rows


def block_cost(context, dim, tiles, m, fold, mode, pairstats, packcycles, repaircycles):
    if tiles not in (4, 8) or fold != 2 or m not in (1, 4, 8):
        raise ValueError("this PV trace is calibrated only for S28 row/tile geometry")
    groups = math.ceil(context / BLOCK)
    width = dim // (tiles // 4)
    rows = m * HEADS_PER_KV
    rows8, tail = divmod(rows, 8)
    # Tail sizes 6,0,0. C25B independently verifies linear row cost.
    r1,r8 = pairstats[1,BLOCK,fold],pairstats[8,BLOCK,fold]
    row_cost = (r8-r1)//7
    tail_values = pairstats.get((tail,BLOCK,fold), r1+(tail-1)*row_cost) if tail else 0
    tc = groups * math.ceil(width/COLS) * (rows8*r8+tail_values)
    # SRAM floor: per pair, 2×128 B B vectors and 64 B shared A per panel
    # on four 64B banks. Wave 1 drain bubbles cover the ideal 5/4 bound.
    bank_floor = groups * math.ceil(width/COLS) * (rows8+bool(tail)) * 40
    assert tc >= bank_floor
    # 4 vector sweeps per P block for exp/mul, local max and exponent handling.
    # TC A byte packing and result adapter remain Wave 4 integration work.
    score_vc = groups * rows * (4 * (BLOCK//16) + 8)
    raw_pack = groups * rows * (packcycles if mode=="split-interpreter" else 8*(BLOCK//16)+24)
    # Vsum reads two signed-16 values/head/channel pair per block from SRAM.
    # A partial Vsum may instead be generated on the VC while appending KV.
    # Repair + integer-to-float adapter, apply block exponent, accumulate.
    # The standalone interpreter repair excludes those three vector stages.
    repair = math.ceil(repaircycles/8) if mode=="split-interpreter" else 4
    fix = groups * (math.ceil(width/16)*rows*(repair+3) + math.ceil(width/16))
    return dict(tc=tc, vc_prepare=score_vc+raw_pack, vc_epilogue=fix, pack=raw_pack,
                bank_floor=bank_floor)


def evaluate(out, tc_log, vc_log, repair_log):
    from sim.gen2_cycle_sim import full_model, READ_IDS, mhhz
    from tools.c24.attention import table
    data = timings(tc_log)
    measured = re.findall(r"done=(\d+)", Path(vc_log).read_text())
    if not measured or len(set(measured)) != 1:
        raise ValueError("missing reproducible VC cycles")
    pack = int(measured[0])
    repair = int(re.search(r"cycles=(\d+)", Path(repair_log).read_text())[1])
    rows, trace = [], []
    for tiles,bw in ((4,109.2e9),(8,163.8e9)):
        for mhz in (501,705):
            for fmt, bytes_ in ((1,15_004_268_288),(2,14_450_000_000)):
                for m,tau in ((1,1),(4,2.25),(8,3.5)):
                    target = math.ceil(bw/tiles*.4e-6/64)
                    for transport,ids in (("32-ID-single-beat",READ_IDS),("target-bandwidth",max(READ_IDS,target))):
                        for mode in ("c25-vc","split-interpreter","split-fast","split-fast-overlap"):
                            costs = None if mode=="c25-vc" else block_cost(32768,256,tiles,m,2,mode,data,pack,repair)
                            bounds = None if costs is None else (
                                costs["tc"],costs["vc_prepare"],costs["vc_epilogue"],mode.endswith("overlap"))
                            cyc,dn,tt=full_model("q27",bytes_,tiles,mhz,bw,m,fmt,32768,ids,
                                                 pv_costs=bounds)
                            attention_layers=16
                            rows.append(dict(tiles=tiles,mhz=mhz,fmt=fmt,m=m,tau=tau,transport=transport,ids=ids,mode=mode,
                                             model_cycles=cyc,wall_ms=1000*cyc/mhhz(mhz),tok_s=tau*mhhz(mhz)/cyc,
                                             dn_exposed_pct=100*dn/cyc,weight_bytes=bytes_,tau_required_for_20=20*cyc/mhhz(mhz),
                                             ddr_only_tok_s=tau*min(bw,ids*64*tiles/.4e-6)/bytes_,
                                             **{key:0 if costs is None else attention_layers*costs[key] for key in
                                                ("tc","vc_prepare","vc_epilogue","pack","bank_floor")}))
                            if transport=="target-bandwidth" and mhz==501:
                                trace.extend(dict(pv_mode=mode,**entry) for entry in tt)
    out.mkdir(parents=True, exist_ok=True)
    table(out/"s28-pv-performance.csv",rows)
    table(out/"s28-pv-trace-ss.csv",trace)


if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("out","tc-log","vc-log","repair-log"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    evaluate(a.out,a.tc_log,a.vc_log,a.repair_log)
