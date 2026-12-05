"""Calibrate Gen3 service scenarios with measured Board W0 and P4-M1 receipts."""
import argparse
import csv
import json
from math import ceil
from pathlib import Path

from tools.c42.perf import traffic

CLOCK = 166_665_000
V = 248320
Q_HEADS = 8
HEAD_DIM = 256
P4 = dict(single_wgt_gbs=10.407, double_consumer_gbs=14.076, mixed_2r1w_gbs=13.200,
          tc_mac_per_clk=246.995, dne_steady_cycles_per_row=17.622,
          dne_retired_cycles_per_row=19.258)
W0 = dict(probe_300_gbs=14.127, probe_250_gbs=11.894, old_tile_250_gbs=7.210,
          old_short_descriptors_gbs=1.4851)


def cycles(n, rate):
    return ceil(n/rate*CLOCK)


def split(model, manifest, context):
    t,_=traffic(manifest,context)
    read_only=["weight","metadata","pad","aux","embedding_read_row"]
    dtype=model["text_config"]
    h,mid=dtype["hidden_size"],dtype["intermediate_size"]
    layers=[*range(24),24]
    rows=[]
    for layer in layers:
        part=f"model.language_model.layers.{layer}."
        if layer==24:
            weights=[manifest["matrices"]["model.language_model.embed_tokens.weight"]]
            extra=[z for key,z in manifest["aux"].items() if key=="model.language_model.norm.weight"]
        else:
            weights=[z for key,z in manifest["matrices"].items() if key.startswith(part)]
            extra=[z for key,z in manifest["aux"].items() if key.startswith(part)]
        raw=sum(z["payload_bytes"] for z in weights)
        weight=sum(z["weight_span_bytes"]+z["metadata_bytes"] for z in weights)
        other=sum(z["bytes"] for z in extra)
        dn=layer<24 and layer%4!=3
        fa=layer<24 and layer%4==3
        if layer==0: other+=t["embedding_read_row"]
        # DN state [16 heads × 128 × 128] plus Conv 6144 × 3.
        state_r=t["dn_read"]//18+t["conv_read"]//18 if dn else (context-1)*1088 if fa else 0
        state_w=state_r if dn else 1088 if fa else 4 if layer==24 else 0
        cycles_tc=ceil(raw*2/P4["tc_mac_per_clk"])
        measured_dne=ceil(2048*P4["dne_retired_cycles_per_row"]) if dn else 0
        # Wave 2 VPU scenario. Stream occupied elements and port/SFU passes.
        # The rates are calibration assumptions; no P4-M2 full-layer cycles.
        vc_elements=2*h+2*mid if layer<24 else h
        if dn: vc_elements+=6144*10+2048*4
        if fa: vc_elements+=Q_HEADS*HEAD_DIM*(4*context+4)
        if layer==24: vc_elements+=V
        vpu_fast=ceil(vc_elements/16)
        vpu_slow=ceil(vc_elements/8)
        row=dict(layer=layer,weight_metadata_b=weight,auxiliary_b=other,state_read_b=state_r,
                 state_write_b=state_w,tc_cycles=cycles_tc,dne_cycles_last_b=measured_dne,
                 vpu_est_low_cycles=vpu_fast,vpu_est_high_cycles=vpu_slow)
        payload=weight+other
        mixed=state_r+state_w
        for name,bw in (("p4_m1_single",P4["single_wgt_gbs"]),("w2_dual_13",13.0),
                        ("w2_dual_upper",P4["double_consumer_gbs"])):
            ddr=cycles(payload,bw*1e9)+cycles(mixed,P4["mixed_2r1w_gbs"]*1e9)
            row[name+"_service_cycles"]=ddr
            row[name+"_wall_low_cycles"]=max(ddr,cycles_tc,measured_dne,vpu_fast)
            row[name+"_wall_high_cycles"]=max(ddr,cycles_tc)+measured_dne+vpu_slow
        rows.append(row)
    assert sum(r["weight_metadata_b"]+r["auxiliary_b"]+r["state_read_b"]+r["state_write_b"]
               for r in rows)==sum(t[x] for x in read_only)+sum(t[x] for x in t if x not in read_only)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("c42",type=Path)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    all_rows=[]
    result={"clock_hz":CLOCK,"board_w0_measured":W0,"p4_m1_component_measured":P4,"estimates":[]}
    for m, ref in (("0.8B",24.40),("2B",10.97)):
        for ctx in (1,128,2048):
            manifest=json.loads((a.c42/f"W-image-{m}"/"wimage.json").read_bytes())
            cfg=json.loads((a.source/m/"config.json").read_bytes())
            rows=split(cfg,manifest,ctx)
            model_rows=[dict(model=m,context=ctx,**row) for row in rows]
            all_rows+=model_rows
            # P4-M2 dispatch RTL proxy puts ~10–13 cycles per command at
            # a short-ack fixture latency. Reserve extra for scheduling.
            for regime in ("p4_m1_single","w2_dual_13","w2_dual_upper"):
                lo=sum(row[regime+"_wall_low_cycles"] for row in rows)+5000
                hi=sum(row[regime+"_wall_high_cycles"] for row in rows)+15000
                result["estimates"].append(dict(model=m,context=ctx,regime=regime,
                    open_tpu_ref=ref,wall_low_cycles=lo,wall_high_cycles=hi,
                    tps_low=CLOCK/hi,tps_high=CLOCK/lo))
    (a.output/"perf.json").write_text(json.dumps(result,indent=2)+"\n")
    with (a.output/"layer-perf.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)


if __name__=="__main__":
    main()
