"""Summarize signed RTL case logs and verify reconstructed switch boundaries."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re


POSITIONS = (0, 15, 318, 1138, 2047)


def checked_cycles(log):
    data = log.read_text()
    assert "ERROR_CODE=0 protocol_errors=0" in data, log
    m = re.search(r"^PASS C44_TILE cycles=(\d+).* AW=(\d+) B=(\d+)", data, re.M)
    assert m and m[2] == m[3], log
    return int(m[1])


def scan_table(scratch, out):
    with (out / "repair-rtl.csv").open("w", newline="") as dest:
        writer = csv.writer(dest)
        writer.writerow(["model", "pos", "full_cycles", "short_cycles", "full_ms_166_665",
                         "short_ms_166_665", "kv_bytes", "kv_sha256"])
        for model in ("0.8B", "2B"):
            for pos in POSITIONS:
                full, short = [scratch/"cases"/model/path/f"repair-pos{pos}"
                               for path in ("full", "short")]
                ref = full.joinpath("write-beats.hex").read_bytes()
                assert ref == short.joinpath("write-beats.hex").read_bytes()
                for case in (full, short):
                    assert "PASS C48C native PREP and companion KV8" in case.joinpath("rtl.log").read_text()
                n, k = (checked_cycles(case/"rtl.log") for case in (full, short))
                record = b"".join(bytes.fromhex(row)[::-1] for row in ref.decode().splitlines())
                assert len(record) == 1088
                writer.writerow([model, pos, n, k, f"{n/166665:.6f}", f"{k/166665:.6f}", 1088,
                                 sha256(record).hexdigest()])


def switch_table(scratch, out):
    rows = ((0, 2, 1, "0.8B-dual-L255-pos0-m2-p2-pfx1"),
            (1, 1, 1, "0.8B-dual-L255-pos1-m1-p1"),
            (2, 2, 2, "0.8B-dual-L255-pos2-m2-p2-pfx2"))
    prior_state, prior_kv = {}, {}
    committed = []
    with (out / "switch-rtl.csv").open("w", newline="") as dest:
        writer = csv.writer(dest)
        writer.writerow(["pos", "m", "committed", "target_cycles", "incoming_state_bytes",
                         "incoming_kv_bytes", "committed_tokens"])
        for pos, slots, keep, name in rows:
            log = scratch / f"chain-rtl-{pos}.log"
            data = log.read_text()
            assert "PASS C48C target TAP" in data and "PASS C44_TILE" in data
            if slots == 2:
                assert f"PASS PFX SELECT prefix={keep}" in data
            case = scratch/"cases"/name/"refs"/"run"
            scene = json.loads(case.joinpath("scenario.json").read_text())
            offsets = {"state": 0, "kv": 0}
            for role, off, filename in scene["initial_windows"]:
                if role in offsets:
                    initial = case.joinpath(filename).read_bytes()
                    assert initial == (prior_state if role == "state" else prior_kv)[off]
                    offsets[role] += len(initial)
            for role, off, filename in scene["expected_windows"]:
                if role == ("pfx_slot0" if slots==2 and keep==1 else "state_out"):
                    prior_state[off] = case.joinpath(filename).read_bytes()
                if role == "kv_out":
                    base = off - 1088*pos
                    prior_kv[base] = prior_kv.get(base,b"") + case.joinpath(filename).read_bytes()[:1088*keep]
            values = [int(v,16) for v in re.findall(r"^P5_MBX slot=\d+ word=0 data=([0-9a-f]+)",data,re.M)[:keep]]
            assert len(values) == keep
            committed.extend(values)
            writer.writerow([pos, slots, keep, checked_cycles(log), offsets["state"], offsets["kv"],
                             " ".join(str(v) for v in values)])
    assert committed == [198,760,2614,369], committed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--switch", action="store_true")
    args = parser.parse_args()
    scan_table(args.scratch, args.out)
    if args.switch:
        switch_table(args.scratch, args.out)
