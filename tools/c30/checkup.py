
"""Generate Gen2.1 traffic and clock scenarios from P2C-R2 QKV counters."""
import argparse
import csv
import json
from pathlib import Path

from tools.c30.schedule import WEIGHT_MAX, tiles_per_program


def projection_cost(matrices):
    transfers = groups = jobs = pushes = 0
    for m in matrices:
        tiles = (m["rows"]+31)//32
        window = m["groups"]*m["dense_record_bytes"]
        per_program = tiles_per_program(window)
        weight_chunks = (window+WEIGHT_MAX-1)//WEIGHT_MAX
        batches = (tiles+per_program-1)//per_program
        groups += tiles*m["groups"]
        jobs += tiles
        pushes += tiles*(weight_chunks+3)+batches*2
        # Native image layout plus extra reads for strided configuration
        # and dynamic per-group scale in the direct-issue schedule.
        transfers += m["end"]-m["offset"]+tiles*m["groups"]*192+batches*m["cols"]*8
    return transfers,groups,jobs,pushes


def state_traffic(metadata, context, draft):
    p = next(p for p in metadata["contexts"] if p["context"]==context)["spans"]
    dn = p["dn_conv_committed"][1]-p["dn_conv_committed"][0]
    layers = 6 + draft
    return dn+layers*context*1088,dn+layers*1088


def rows(archive):
    for model in ("0.8B","2B"):
        for fmt in (1,2):
            key = f"{model}-f{fmt}"
            metadata = json.loads((archive/"models"/f"{key}-gen21.json").read_bytes())
            golden = json.loads((archive/"projection"/key/"p2c.json").read_bytes())
            fixture = json.loads((archive/"projection"/key/"case.json").read_bytes())
            cycles = golden["tc_busy_cycles"]/(fixture["groups"]*fixture["tiles"])
            acceptance_trace = archive/"cpu"/f"{model}-f1"/"trace.json"
            fallback = json.loads(acceptance_trace.read_bytes())
            for context in (128,2048):
                m = metadata["matrices"]
                main = [v for k,v in m.items() if not k.startswith("mtp.")]
                # A tied full-vocabulary projection is performed once for
                # each draft candidate as well as for target verification.
                head = [v for k,v in m.items() if "embed_tokens" in k]
                if len(head)!=1:
                    raise ValueError("tied vocabulary matrix missing")
                draft = [v for k,v in m.items() if k.startswith("mtp.")]+head
                for k in (0,1):
                    wt,g,jobs,pushes = projection_cost(main+draft*k)
                    state_read,state_write = state_traffic(metadata,context,k)
                    # K=1 target verification may check two rows together. Use
                    # one shared weight read and bracket one vs two TC passes.
                    if not k:
                        acceptance = 0.0
                    else:
                        a = fallback["natural_accepts"]
                        r = fallback["natural_rejects"]
                        acceptance = a/(a+r)
                    delivered = 1+acceptance
                    for mhz in (150.0,166.665,200.0):
                        read_nominal = 9.3523*mhz/200
                        write_nominal = 3.1412*mhz/200
                        rd = (wt+state_read)/(read_nominal*1e6)
                        wr = state_write/(write_nominal*1e6)
                        projection_floor = g*cycles/(mhz*1000)
                        group_upper = g + projection_cost(main)[1]*k
                        projection_unoverlapped = group_upper*cycles/(mhz*1000)
                        hi = max(rd,wr,projection_floor)
                        low = rd+wr+projection_unoverlapped
                        yield dict(model=model,format={1:"W4+zp",2:"MXFP4"}[fmt],context=context,draft_k=k,
                                   mhz=mhz,read_assumed_GBs=read_nominal,write_assumed_GBs=write_nominal,
                                   traffic_read_B=wt+state_read,traffic_state_write_B=state_write,
                                   projection_groups_min=g,projection_groups_serial=group_upper,
                                   grouped_tc_jobs_min=jobs,projection_pushes_M1_shape=pushes,
                                   qkv_wall_calibration_cycles=golden["cycles"],tc_busy_cycles_per_group=cycles,
                                   board_read_ms=rd,board_write_ms=wr,tc_ms_min=projection_floor,
                                   min_covered_ms=hi,serial_covered_ms=low,delivered_assumption=delivered,
                                   delivered_assumption_source="W4 short CPU trace; reused as scenario for MXFP4" if k else "one token",
                                   serial_covered_tps=1000*delivered/low,
                                   max_overlap_covered_tps=1000*delivered/hi)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    ar = p.parse_args().archive
    result = list(rows(ar))
    with (ar/"checkup-v2.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,list(result[0]))
        w.writeheader()
        w.writerows(result)
    (ar/"checkup-v2.json").write_text(json.dumps(dict(
        schema="C30Checkup/2",calibration="P2C R2 frozen QKV wrapper busy cycles and archived 400ns HP fixture",
        calibration_reference_89_cycle_G64="separate one-group benchmark, not whole-model wall",
        scope="projection TC + projection input and state traffic only, before VC/NPC/PS/IRQ and contention",
        hard_full_layer_calibration=None,
        extrapolation="scaled HP fixture rates, no physical-board measurements; the serial case excludes unmodeled work",
        rows=result),indent=2)+"\n")


if __name__=="__main__":
    main()
