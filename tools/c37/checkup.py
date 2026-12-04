"""Produce the C37 measured, architectural-reference and projection ledgers."""
import argparse
import json
from pathlib import Path
import struct


def file(root,name):
    return json.loads((root/name).read_bytes())


def events(root,name):
    path=root/name
    return [json.loads(row) for row in path.read_bytes().splitlines()] if path.is_file() else []


def load_commit(root,name,head):
    rows=events(root,name)
    committed=[r for r in rows if r.get("event")==head]
    if len(committed)!=1:
        return None
    result=committed[0]
    if result["ddr_diff_bytes"] or result["sc_cycles"] or result["starts"]!=1 or result["last_b"]>=result["cycles"]:
        raise ValueError(f"invalid evidence {name}")
    if head=="commit" and "result_bytes_checked" not in result:
        # The first capture counted the entire DDR beat. Only the ID is defined.
        result=dict(result,verified_bytes=result["verified_bytes"]-60,result_bytes_checked=4)
    return result


def rate(cycles,hz):
    return dict(clock_hz=hz,cycles=cycles,pl_ms=cycles/hz*1000,pl_tokens_per_second=hz/cycles)


def collect(root,c36,fpga):
    old=file(c36,"checkup-v2.4.json")
    stages={}
    for name in ("m1","m2"):
        stage=events(root,f"p3-{name}/native-l0-final.jsonl")
        if len(stage)!=1 or stage[0]["ddr_diff_bytes"] or stage[0]["sc_cycles"]:
            raise ValueError(f"P3 {name} L0 missing a valid RTL result")
        rows=stage[0]
        stages[name]=dict(**rows,speedup_vs_c36=old["stages"][0]["cycles"]/rows["cycles"])
    checked={}
    for model,expect,prefix,folder in (("0.8B",198,"full-single-rtl","ctx-08b-start"),
                                        ("2B",8678,"full-2b-rtl","ctx-2b-start")):
        facts=file(root,f"{folder}/case.json")
        tcm=file(root,f"{folder}/tcm.json")
        replay=file(root,f"behavior-{model}.json")
        rom=(root/folder/"vc.bin").read_bytes()
        pages=[4*(max(i for i,(word,) in enumerate(struct.iter_unpack("<I", page)) if word)+2)
               for page in (rom[:2048],rom[2048:])]
        fixed=root/("single-08b" if model=="0.8B" else "single-v2-2b")
        if len(rom)!=4096 or max(pages)>2048 or tcm["required_bytes"]>16384:
            raise ValueError("linked image exceeds Gen2.2 RAM")
        new=load_commit(root,f"{prefix}.jsonl","commit")
        if new and (new["token"]!=expect or [r["layer"] for r in events(root,f"{prefix}.jsonl")
                               if r.get("event")=="layer_hidden_exact"]!=list(range(24))):
            raise ValueError("full-model RTL token/hidden evidence does not match")
        if len(replay["steps"])!=8 or any(row["starts"]!=1 for row in replay["steps"]):
            raise ValueError("behavioral replay must exercise eight single-start tokens")
        checked[model]=dict(
            tcm=tcm,vc_bytes=len(rom),vc_page_used_bytes=pages,
            fixed_ctx1_tcm_bytes=(fixed/"npc.bin").stat().st_size,pool_bytes=facts["pool_bytes"],
            frozen_p3_m2_first_token=new,
            native_dynamic_image_arithmetic_verified_at_8_steps=False,
            behavioral_scope=replay["scope"],
            behavioral_token_ids=[r["token"] for r in replay["steps"]],
            behavioral_mtp_accept=sum(r["accepted"] for r in replay["mtp"]),
            behavioral_mtp_reject=sum(not r["accepted"] for r in replay["mtp"]),
            p3_fixed_cycle_extrapolation=[rate(new["cycles"],hz) for hz in (166_665_001,199_998_001)] if new else [],
            a15_iso_cycle_scenario=[rate(new["cycles"],hz) for hz in (501_000_000,705_000_000)] if new else []
        )
    faults={}
    for label in ("B","NaN"):
        ev=events(root,f"fault-{label}.jsonl")
        if ev and not ev[-1]["state_unchanged"]:
            raise ValueError(f"{label} advanced state")
        faults[label]=ev[-1] if ev else None
    late=events(root,"fault-late-B-ctx128.jsonl")
    if late:
        if late[-1].get("event")!="rejected" or not late[-1]["state_unchanged"]:
            raise ValueError("late B did not preserve active KV8 history")
        faults["late_B_ctx128"]=late[-1]
    fib=file(root,"behavior-2B-fib.json")
    outcomes=fib.get("fib_tests",[])
    legacy_stages=old["stages"]
    legacy={key:sum(row[key] for row in legacy_stages)
            for key in ("cycles","tc_busy_cycles","vc_busy_cycles","tma_busy_cycles",
                        "ddr_read_bytes","ddr_write_bytes","starts","pushes")}
    legacy["any_engine_idle_cycles"]=legacy["cycles"]-sum(legacy[f"{key}_busy_cycles"]
                                                          for key in ("tc","vc","tma"))
    current=checked["0.8B"]["frozen_p3_m2_first_token"]
    delta=None
    if current:
        delta=dict(wall_cycles=current["cycles"]-legacy["cycles"],
                   wall_change_pct=100*(current["cycles"]/legacy["cycles"]-1),
                   any_engine_idle_at_least=current["cycles"]-sum(current[f"{key}_busy"]
                                                                  for key in ("tc","vc","tma")))
    dynamic=load_commit(root,"dynamic-full-0.8b-rtl.jsonl","commit")
    if dynamic and (dynamic["token"]!=198 or [r["layer"] for r in events(root,"dynamic-full-0.8b-rtl.jsonl")
                    if r.get("event")=="layer_hidden_exact"]!=list(range(24))):
        raise ValueError("shipped image does not match the 0.8B whole-model oracle")
    return {
        "schema":"C37 checkup-v3.0", "contract":"Gen2.2-Final-v2",
        "p3_m1":"413afabe08def42d45892fc4f127f933a0afc534",
        "p3_m2":"f61951227127ae52cb784b47aceb3eef3c782efd",
        "c36":[*old["frequencies"],dict(kind="R4 Step18 normalized PL projection",**old["step18_board_projection"])],
        "p3_0.8B_l0_rtl":stages,"models":checked,
        "p3_m2_0.8B_shipped_image_first_token":dynamic,
        "c36_0.8B_rtl_all_stages_sum":legacy, "c37_0.8B_wait_delta":delta,
        "independent_c36_identity":file(root,"reference-identity.json"),
        "p3_m2_native_kv8_ctx128_probe":load_commit(root,"native-ctx128.jsonl","history_probe"),
        "faults":faults,
        "behavioral_fib":dict(scope=fib.get("fib_scope"),passes=sum(r["actual"]==r["expected"] for r in outcomes),
                           tested=len(outcomes),positions=len(fib["steps"])),
        "ddr":dict(standalone_board_probe_gb_s=14.124,source=str(fpga/"p3-m2-report.md"),
                   transport_ceiling_gb_s={str(hz):min(14.124,hz*64/1e9) for hz in (166_665_001,199_998_001)},
                   simulation_rtt_cycles=80, board_full_model_measured=False),
        "scope":{"c36_r4":"Estimate from Stage18 board-vs-RTL calibration.",
                 "p3": "Scale measured M2 RTL cycles at scenario clocks, no board timing claim.",
                 "a15":"Reuse P3 cycle count to normalize frequency only, no A15 RTL, memory-system or P&R claim.",
                 "behavior":"Exact token/state at each architectural layer boundary; VC/TC arithmetic uses Wave2 C99 model.",
                 "long_context":"Independent L3 dynamic native-KV8 arithmetic plus whole-image ISA transport checks."}
    }


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","c36","fpga"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    r=collect(a.root,a.c36,a.fpga)
    (a.root/"checkup-v3.0.json").write_text(json.dumps(r,indent=2)+"\n")
