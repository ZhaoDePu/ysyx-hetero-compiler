
"""Generate C26 transport inputs and summarize C28 RTL measurements."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

LABELS = ("long_read_dual", "long_write", "qwen_shard_read", "qwen_shard_write")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wire_bytes(path):
    return b"".join(bytes.fromhex(line)[::-1] for line in path.read_text().splitlines())


def prepare(source, dest):
    dest.mkdir(exist_ok=True)
    info = json.loads((source / "format.json").read_text())
    if tuple(info[k] for k in ("sdk_format", "group", "folded_lines", "logical_rows")) != (1,64,2,4):
        raise ValueError("not the C26 W4+zp G64/F2/M4 fixture")
    result = {}
    for name,inputs in (("read",("a.hex","b0.hex","b1.hex","scale.hex")),("write",("expected.hex",))):
        blobs = [wire_bytes(source / member) for member in inputs]
        payload = b"".join(blobs)
        if not payload or len(payload)%64:
            raise ValueError("unaligned shard")
        out = dest / f"{name}-shard.hex"
        with out.open("w",encoding="ascii") as f:
            for start in range(0,len(payload),64):
                f.write(payload[start:start+64][::-1].hex()+"\n")
        result[name] = dict(bytes=len(payload),beats=len(payload)//64,sha256=digest(out),
                            inputs=[dict(file=i,bytes=len(b),sha256=digest(source/i))
                                    for i,b in zip(inputs,blobs)])
    (dest/"shard-provenance.json").write_text(json.dumps(
        dict(source=source.name,data=info,ext_row=62,segments=result),indent=2)+"\n")


def records(path,prefix):
    return [{k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",line)}
            for line in path.read_text().splitlines() if line.startswith(prefix+" ")]


def summarize(dest,source):
    fuzz,perf={},[]
    for version in (1,2):
        rows=records(dest/f"v{version}-rtl.log","C28_TMA_FUZZ_PASS")
        if len(rows)!=48 or {r["seed"] for r in rows}!=set(range(48)) or any(
            r["version"]!=version or r["bytes"]!=57344 for r in rows
        ):
            raise ValueError(f"v{version} fuzz coverage mismatch")
        fuzz[str(version)]={
            "cases":len(rows),
            "checked_bytes":sum(r["bytes"] for r in rows),
            "read_addresses":sum(r["ar"] for r in rows),
            "write_addresses":sum(r["aw"] for r in rows),
            "reordered_ids":sum(r["reorder"] for r in rows),
            "store_retirements_after_B":sum(r["stores"] for r in rows),
            "max_read_burst_beats":max(r["max_ar"] for r in rows),
            "max_write_burst_beats":max(r["max_aw"] for r in rows),
            "wall_cycles":sum(r["cycles"] for r in rows),
        }
        evidence=fuzz[str(version)]
        if not evidence["reordered_ids"] or not evidence["store_retirements_after_B"]:
            raise ValueError("fixture did not exercise reorder/retirement")
        if dest.joinpath(f"v{version}-negative.log").read_text().count("C28_FROZEN_NEGATIVE_PASS")!=1 or \
           dest.joinpath(f"v{version}-epoch.log").read_text().count("C28_FROZEN_EPOCH_PASS")!=1:
            raise ValueError("negative/epoch evidence missing")
        rows=records(dest/f"v{version}-perf.log","C28_TMA_BENCH")
        expected={(m,0) for m in range(4)}
        if version==2:
            expected.add((1,1))
        if len(rows)!=len(expected) or {(r["mode"],r["bond_gap"]) for r in rows}!=expected:
            raise ValueError("throughput coverage mismatch")
        for r in rows:
            if r["rtt"]!=80 or r["version"]!=version or not (0<r["active"]<=r["cycles"]):
                raise ValueError("incorrect benchmark timing")
            if r["mode"]<2 and r["bytes"]!=1024*1024:
                raise ValueError("incorrect continuous stream length")
            r.update(name=LABELS[r["mode"]],clock_mhz=200,rtt_ns=400,
                     end_to_end_gbps=r["bytes"]*0.2/r["cycles"],active_gbps=r["bytes"]*0.2/r["active"])
        perf.extend(rows)
    md=json.loads((dest/"shard-provenance.json").read_text())
    for name,mode in (("read",2),("write",3)):
        if any(r["bytes"]!=md["segments"][name]["bytes"] for r in perf if r["mode"]==mode):
            raise ValueError("shard beat count differs from C26 payload")
    v2={r["name"]:r["end_to_end_gbps"] for r in perf if r["version"]==2 and not r["bond_gap"]}
    result=dict(fuzz=fuzz,bandwidth=perf,v2_gbps=v2,
                handoffs={name:digest(p/"SHA256SUMS.txt") for name,p in source.items()},
                caveat="Frozen VQ plus standalone TMA at 200 MHz and 400 ns base AXI RTT. "
                       "Long rows assume pipelined ordered SRAM returns. No FPGA or whole-Bond bandwidth claim.")
    (dest/"tma-metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    with (dest/"tma-bandwidth.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,list(perf[0])); w.writeheader(); w.writerows(perf)
    report=[
      "# C28 TMA burst replay",
      "",
      "The same 48 C27 programs and final SRAM/DDR vectors are used by both builds. "
      "The fixture tests 200 MHz with 80-cycle AXI response delay. Fuzz adds pseudo-random "
      "response delay and independent backpressure on all channels. R beats remain ordered per ID, "
      "with randomized cross-ID selection. AW and W advance independently. Each store is "
      "checked for retirement after its last accepted B. MPU and cancel/epoch cases are separate.",
      "",
      "| RTL | Cases | Bytes compared | Cross-ID reorder events | Store retirements after B |",
      "| --- | ---: | ---: | ---: | ---: |",
    ]
    for v,r in fuzz.items():
        report.append(f'| v{v} | {r["cases"]} | {r["checked_bytes"]:,} | {r["reordered_ids"]:,} | {r["store_retirements_after_B"]:,} |')
    report.extend(["",
      "| RTL | Test | Bytes | Cycles | Data window cycles | End-to-end GB/s | Data window GB/s | AR / AW |",
      "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"])
    for r in perf:
        suffix=" + credit bubble" if r["bond_gap"] else ""
        report.append(f'| v{r["version"]} | {r["name"]}{suffix} | {r["bytes"]:,} | {r["cycles"]:,} | '
                      f'{r["active"]:,} | {r["end_to_end_gbps"]:.3f} | {r["active_gbps"]:.3f} | {r["ar"]} / {r["aw"]} |')
    report.extend(["",
      "The real short transfer reuses bytes from C26 Qwen3.5-2B W4+zp L0 QKV G64/F2/M4. "
      "Read concatenates the activation/two weight lanes/scales, while write transports the "
      "64-bit-padded C golden accumulator fixture. These measure transport only, with the "
      "DDR payload starting two beats short of a 4 KiB boundary.",
      "",
      "The standalone transport can accept a fresh SRAM prefetch on the same cycle as read return. "
      "The frozen full Tile uses the Bond arbitration and a single SRAM read credit and has the baseline "
      "TMA datapath. The credit-bubble row isolates removal of same-cycle refill while leaving "
      "the rest of the standalone fabric unchanged. Neither row includes actual shared-bank "
      "arbitration or physical HP bandwidth.",
      ""])
    (dest/"TMA-REPORT.md").write_text("\n".join(report))
    print(json.dumps({"fuzz":fuzz,"v2_gbps":v2}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest="action",required=True)
    gen=commands.add_parser("prepare")
    gen.add_argument("source",type=Path)
    gen.add_argument("out",type=Path)
    rep=commands.add_parser("summarize")
    rep.add_argument("out",type=Path)
    rep.add_argument("v1",type=Path)
    rep.add_argument("v2",type=Path)
    a=p.parse_args()
    if a.action=="prepare":
        prepare(a.source,a.out)
    else:
        summarize(a.out,{"v1":a.v1,"v2":a.v2})


if __name__=="__main__":
    main()
