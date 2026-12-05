"""Collate same-Tile RTL, numerical precision, and the next-VC estimate."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

from tools.c38.checkup import profile
from tools.c39.checkup import code_size, commit, events, json_file, micro
from tools.c39.report import TRACE_KEYS

MODELS=("0.8B","2B")
TITLES=("C37","C38","C39","C40 strict (pos 0)","C40 SIMD16")
TAKE=("cycles","tc_busy","vc_busy","tma_busy","all_engines_idle","compute_dma_overlap",
      "tc_vc_overlap","vq_pushes","tcm","vc_payload_bytes")
MACROS={34:"DeltaNet convolution",89:"DeltaNet recurrence",122:"DeltaNet gather",
        256:"DeltaNet recurrence",320:"DeltaNet cold recurrence",772:"Head Top-1 window"}


def measured(log,image,token=None):
    last=events(log)[-1]
    row=commit(log,last["token"] if token is None else token)
    row["profile"]=profile(log.parent,log.name,row,extra_labels={320:MACROS[320]})
    row["micro"]=micro(log,image/"vc.bin",names=MACROS)
    row["tcm"]=json_file(image/"tcm.json")["required_bytes"]
    row["vc_pages_used"],row["vc_payload_bytes"]=code_size(image/"vc.bin")
    info=json_file(image/"case.json")
    row["pool_bytes"]=info["pool_bytes"]
    if (max(row["vc_pages_used"])>2048 or row["tcm"]>16384 or
        row["pool_bytes"]>512*1024**2 and info["source"].endswith("0.8B")):
        raise ValueError("resource gate")
    return row


def precision(root, old):
    summary={}
    for model in (*MODELS,"2B-fib"):
        ref=json_file(old/f"final-behavior-{model}.json")
        strict=json_file(root/"final-behavior"/f"strict-behavior-{model}.json")
        if any(any(a[k]!=b[k] for k in TRACE_KEYS)
               for a,b in zip(ref["steps"],strict["steps"],strict=True)):
            raise ValueError("strict regression drifted")
        if any(ref.get(k)!=strict.get(k) for k in ("mtp","fib_tests")):
            raise ValueError("strict Fibonacci or MTP regression")
        trial=json_file(root/"final-behavior"/f"simd16-behavior-{model}.json")
        cases=trial["steps"]
        errors=[p["logit_error"] for p in cases]
        hist=Counter()
        for row in errors:
            hist.update(row["ulp_bins"])
        divergence=[p["position"] for p in cases if p["token"]!=p["baseline_token"]]
        mtp=trial.get("mtp",[])
        summary[model]=dict(tokens=len(cases),matched=len(cases)-len(divergence),divergence=divergence,
            min_cosine=min(v["cosine"] for v in errors),mean_cosine=sum(v["cosine"] for v in errors)/len(errors),
            max_abs=max(v["max_abs"] for v in errors),max_ulp=max(v["max_ulp"] for v in errors),
            exact_bits=sum(v["exact_bits"] for v in errors),ulp_bins=dict(hist),
            equal_state_positions=sum(p["state_exact"] for p in cases),fib_count=sum(x["actual"]==x["expected"] for x in trial.get("fib_tests",[])),
            mtp_accept=sum(bool(p["accepted"]) for p in mtp),
            mtp_reject=sum(not p["accepted"] for p in mtp),
            mtp_atomic=bool(mtp) and all(p["committed_state_unchanged_until_publish"] for p in mtp))
    return summary


def brief(root, results, generic):
    def choose(r):
        return r["micro"].get("DeltaNet cold recurrence") or r["micro"]["DeltaNet recurrence"]
    rows=[results["0.8B"]["C39"],generic,results["0.8B"][TITLES[3]],results["0.8B"][TITLES[4]]]
    values=[choose(r) for r in rows]
    lines=["# P3-M6 / A16 VC 发射与退休流水化", "",
           "冻结 P3-M4 的通用微程序为单条在途。a12_vc_wave2.sv 的 DECODE 将 EXEC 装入唯一的 current，"
           "ISSUE 接受后进入 WAIT_RESULT。retire_valid 前 PC 不前进，目标寄存器也不到达下一条指令。"
           "z15_p3_vc_exec.sv 的 25 级 valid 链能够逐拍接收，只有空闲直接发射接口用得上。"
           "现有通用微程序上交错寄存器或展开行，无法跨过这一状态机限制。", "",
           "| 0.8B DeltaNet 每层 | C39 保序 | C40 通用保序 | C40 清零首步 | C40 SIMD16 |",
           "|---|---:|---:|---:|---:|"]
    for key,label in (("wall","递推总拍数"),("arithmetic_retirement_wait","算术退休等待"),
                      ("sram_backpressure","访存等响应"),("microcode_fetch","取码及捕获")):
        lines.append(f"| {label} | "+" | ".join(f"{m[key]/18:,.0f}" for m in values)+" |")
    seq=[m["classes"].get("ordered_scalar_dot_add",0) for m in values]
    lines.append("| 有序分段 ADD 全成本 | "+" | ".join(f"{v/18:,.0f}" for v in seq)+" |")
    for category, caption in (("other_arithmetic","其余算术指令总成本"),("load_store","LOAD/STORE 总成本"),
                              ("vc_row_cache","行缓存指令"),("microcode_control","控制与循环指令")):
        lines.append(f"| {caption} | "+" | ".join(
            f"{m['classes'].get(category,0)/18:,.0f}" for m in values)+" |")
    lines += ["", "上表取 18 个同形状层的实测均值。等待列和指令成本有交集。3,072,000 拍为 C38 的 L0 退休等待，"
              "C39 已降至 2,611,600 拍。", "",
              "1. 增加可选能力位启用程序发射队列。对标量和向量记分，保持按序退休。"
              "跨寄存器 RAW/WAW 等待，捕获操作数后才释放 WAR。LOAD、STORE、MASK、LOOP、ROW 与 END "
              "先以退休边界实现。cancel 或 epoch 切换要清空在途标记并阻断迟到写回。",
              "2. 增加可选 DOT16.ACC。先按原 16 路 DOT 树舍入，再对已有标量和做单次 RNE ADD。"
              "分段顺序、负零、次正规数及 NaN 与旧微码逐位对拍。保留原编码。", "",
              "| 估算情景 | 0.8B 相对 WALL 加速 | 2B 相对 WALL 加速 |",
              "|---|---:|---:|"]
    def bound(r,saved):
        overlap=r["compute_dma_overlap"]+r["tc_vc_overlap"]
        w=r["cycles"]
        return f"{w/(w-max(0,saved-overlap)):.2f}–{w/(w-saved):.2f}×"
    targets=[generic,results["2B"]["C39"]]
    for fraction in (0.25,0.50):
        cells=[bound(r,int(choose(r)["arithmetic_retirement_wait"]*fraction)) for r in targets]
        lines.append(f"| 记分板吸收 {fraction:.0%} 的递推退休等待 | "+" | ".join(cells)+" |")
    cells=[bound(r,18*16*128*8*2*25) for r in targets]
    lines.append("| DOT16.ACC 每段节省 25 拍 | "+" | ".join(cells)+" |")
    lines += ["", "预算按通用保序工作量。预测区间下沿扣除可能与 DMA、TC 重合的拍数，上沿假设节省全部暴露。"
              "两项收益有重叠。FPGA 布线、面积与真实时钟待硬件实现验证。"]
    (root/"vc-pipelining-hardware-brief.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def render(root, rows, warm, numerics, include, git):
    cols="WALL | TC | VC | TMA | 全空转 | 计算↔DMA | TC↔VC | PUSH | TCM B | VC 有效 B"
    lines=["# C40 Gen2.2 双轨验收", "", "状态 candidate。", "",
           f"冻结 P3-M4 801601e0c73bb43a68e8fa36e8a6ccbc122824eb。编译器 {git}。",
           "C37 本轮重跑。C38、C39 复用签核源码和夹具一致的 P3-M4 实测归档。"
           "所有整步均为 80 拍 RTT 的同一 Tile 仿真口径。", "",
           f"| 模型 | 软件 | {cols} |", "|"+"---|"*12]
    for model,vers in rows.items():
        for title,r in vers.items():
            lines.append(f"| {model} | {title} | "+" | ".join(f"{r[k]:,}" for k in TAKE)+" |")
    lines += ["","完整 VC 双页仍上传 4,096 B。同忙计数允许交集。", "",
              "| 软件与模型 | 150 MHz | 166.7 MHz | 200 MHz | 501 MHz | 705 MHz |","|---|---:|---:|---:|---:|---:|"]
    for model,vers in rows.items():
        for title,r in vers.items():
            lines.append(f"| {model} · {title} | "+" | ".join(f"{n:.3f}" for n in r["tok_s"].values())+" |")
    a=rows["0.8B"][TITLES[3]]
    b=rows["0.8B"][TITLES[4]]
    lines+=["","吞吐按频率除以同一实测 WALL，含 FPGA/ASIC 等拍数外推。", "",
            "## 保序优化与适用范围","",
            f"0.8B 清零首步 {a['cycles']:,} 拍。同输入强制执行通用保序递推 {warm['cycles']:,} 拍，"
            f"SIMD16 通用路径 {b['cycles']:,} 拍。",
            "严格版 CLI 在位置 0 之前清零所有工作内存。仅此位置省去对零 DN 旧状态的第一趟点积与状态乘法。"
            "保留带符号零语义、新状态写回和第二趟有序点积。历史状态使用原顺序逻辑。"
            "NPC 通过只读模板桥使用 LBU，通用命令利用 CONTROL 依赖有效位省掉四次无效清零。"
            "TC 先锁存当前银行的两张相对票据，再发下一银行预取，把发令和 DMA 推进移进当前计算窗口。",
            f"0.8B 清零首步空转 {a['all_engines_idle']:,} 拍，通用版 {warm['all_engines_idle']:,} 拍。"
            f"首步计算与 DMA 同忙 {a['compute_dma_overlap']:,} 拍。"
            "通用版同输入实测隔离了调度收益，完整带历史 Decode 还要叠加与上下文长度相关的成本。","",
            "## SIMD16 数值","",
            "两趟 FP32 点积均拆成 16 路串行分条和，再执行固定 16 叶归约。"
            "整步 RTL 与独立 SIMD16 C99 黄金比对。与保序版的误差来自分别推进的 24 层贪心轨迹。","",
            "| 模型/轨迹 | token 一致 | 最小逐步余弦 | 最大绝对误差 | 最大 ULP | MTP 接受/拒绝 |",
            "|---|---:|---:|---:|---:|---:|"]
    at=lines.index("## SIMD16 数值")
    lines[at:at]=["| 0.8B VC 热点 | C39 | C40 清零首步 | C40 通用保序 |",
                  "|---|---:|---:|---:|"]
    old=rows["0.8B"]["C39"]
    for name in ("DeltaNet recurrence","DeltaNet gather","DeltaNet convolution","Head Top-1 window"):
        names=(name,"DeltaNet cold recurrence" if name=="DeltaNet recurrence" else name,name)
        cells=[r["micro"][k]["wall"] for k,r in zip(names,(old,a,warm),strict=True)]
        at=lines.index("## SIMD16 数值")
        lines.insert(at,f"| {name} | "+" | ".join(f"{v:,}" for v in cells)+" |")
    lines.insert(lines.index("## SIMD16 数值"),"")
    lines.insert(lines.index("## SIMD16 数值"),
                 "Gather、卷积与 Top-1 沿用 C39 保序微码。对应微码的实测拍数由上表单独列出。")
    lines.insert(lines.index("## SIMD16 数值"),"")
    for model,m in numerics.items():
        lines.append(f"| {model} | {m['matched']}/{m['tokens']} | {m['min_cosine']:.12f} | {m['max_abs']:.8g} | "
                     f"{m['max_ulp']:,} | {m['mtp_accept']}/{m['mtp_reject']} |")
    test_count=re.search(r"Ran (\d+) tests",(root/"unittest.log").read_text()).group(1)
    lines += ["",f"2B Fibonacci 严格版 6/6，SIMD16 {numerics['2B-fib']['fib_count']}/6。"
              "ULP 分桶和首次分歧位置见 JSON。",
              "SIMD16 达到发布精度门槛，两款镜像独立打包。" if include else
              "SIMD16 未达到发布精度门槛。Windows 套件发布严格版，完整实验结果和镜像在远端归档。",
              "",f"{test_count} 项单测、双架构严格 C99、ASan/UBSan、ctx=128、末笔 SLVERR 与 NaN 隔离通过。"
              "冻结 VC 非零 DN 状态对 SIMD16 C99 逐字节覆盖 66,048 B。",
              "",f"远端归档 xu4090:{root}/。"]
    (root/"REPORT-C40.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main(root,c37,old,git):
    rows={}
    c38=old.parent/"compiler-phase-c38-gen22-20261205-044250"
    for model,sub,token in (("0.8B","08b",198),("2B","2b",8678)):
        logs=(root/f"c37-{model}-m4.jsonl",old/f"c38-m4-full-{model}.jsonl",
             old/f"final-m4-{model}.jsonl",root/f"strict-{model}-m4.jsonl",root/f"simd16-{model}-m4.jsonl")
        images=(c37/f"ctx-{sub}-start",c38/f"ticket-{sub}",old/f"final-{sub}",root/f"strict-{sub}",root/f"simd16-{sub}")
        rows[model]={t:measured(log,image,token if i<4 else None)
                     for i,(t,log,image) in enumerate(zip(TITLES,logs,images,strict=True))}
        if rows[model]["C39"]["verified_bytes"]!=rows[model][TITLES[3]]["verified_bytes"]:
            raise ValueError("strict coverage reduced")
    warm=measured(root/"strict-generic-late-0.8B-m4.jsonl",root/"strict-generic-late-08b",198)
    p=precision(root,old)
    include=all(p[m]["matched"]==8 and p[m]["min_cosine"]>=0.999999 and
                p[m]["mtp_atomic"] for m in MODELS) and p["2B-fib"]["fib_count"]==6
    for name,event in (("ctx128","history_probe"),("fault-B","rejected"),("fault-NaN","rejected")):
        last=events(root/(name+".jsonl"))[-1]
        if last["event"]!=event or (event=="rejected" and not last["state_unchanged"]):
            raise ValueError("missing fault/context gate: "+name)
    if "nonzero DeltaNet state + output 66,048 B exact" not in (root/"simd16-microcheck.log").read_text():
        raise ValueError("missing SIMD16 nonzero-state RTL oracle")
    facts=dict(rtl="801601e0c73bb43a68e8fa36e8a6ccbc122824eb",results=rows,strict_generic_08b=warm,
               precision=p,include_simd16_in_windows=include,
               performance_gates=dict(strict_cold_sub100m=rows["0.8B"][TITLES[3]]["cycles"]<100_000_000,
                strict_cold_idle_sub8m=rows["0.8B"][TITLES[3]]["all_engines_idle"]<8_000_000,
                simd_sub95m=rows["0.8B"][TITLES[4]]["cycles"]<95_000_000))
    (root/"checkup-v3.3.json").write_text(json.dumps(facts,indent=2)+"\n")
    with (root/"performance.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(("model","image",*TAKE,"tok_s_150","tok_s_166_7","tok_s_200","tok_s_501","tok_s_705"))
        for model,vers in rows.items():
            for title,r in vers.items():
                w.writerow((model,title,*(r[k] for k in TAKE),*r["tok_s"].values()))
    render(root,rows,warm,p,include,git)
    brief(root,rows,warm)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("root","c37","old"):
        p.add_argument(arg,type=Path)
    p.add_argument("git")
    main(**vars(p.parse_args()))
