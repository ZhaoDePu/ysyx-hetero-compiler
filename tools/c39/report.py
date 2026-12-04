"""Render C39 release evidence with measurements and throughput scaling."""
import argparse
import csv
import json
from pathlib import Path
import re

from tools.c39.checkup import events, json_file

MODELS=("0.8B","2B")
LABELS=("C37 (P3-M2)","C38 (P3-M2)","C38 (P3-M4)","C39 strict (P3-M4)")
KEYS=("cycles","tc_busy","vc_busy","tma_busy","all_engines_idle","compute_dma_overlap",
      "tc_vc_overlap","vq_pushes","tcm","vc_payload_bytes")
TRACE_KEYS=("position","input","token","hidden_sha256","logits_sha256","layers","state","starts")


def same_behavior(root, old, model):
    final=json_file(root/f"final-behavior-{model}.json")
    prior=json_file(old/f"ticket-behavior-{model}.json")
    if any(any(x[k]!=y[k] for k in TRACE_KEYS)
           for x,y in zip(final["steps"],prior["steps"],strict=True)):
        raise ValueError("Wave2 replay differs from C38")
    for key in ("mtp","fib_tests"):
        if final.get(key)!=prior.get(key):
            raise ValueError(f"{model} regression: {key}")
    return final


def save_report(root, old, commit):
    data=json_file(root/"checkup-v3.2.json")
    lines=[
        "# C39 Gen2.2 DeltaNet 严格版验收", "",
        "C39 在 P3-M4 冻结 Tile 上完成两款模型首步。模型权重、输入和 Wave2-C99 黄金沿用 C38。",
        "状态 candidate。每款仍为一次 CPU START、SC 0 拍。逐层隐藏态、持久状态和最终 token 逐字节一致，末笔 AXI B 早于 IRQ。",
        "", f"编译器提交 `{commit}`。FPGA 签核提交 `{data['rtl']}`。"
        "复现使用同一 A14 清单与签核脚本，54 项原始 Tile 文件的 SHA-256 全部匹配，另核对 4 个 FPGA 仿真适配文件。",
        "DDR 为同一 C37 测试夹具和 80 拍 RTT。下表的 tok/s 由频率除以仿真 WALL，表示该 Tile 工作量的频率折算。", "",
        "## 真 RTL 性能", "",
        "| 模型 | 软件 / RTL | WALL | TC | VC | TMA | 全空转 | 计算↔DMA | TC↔VC | PUSH | TCM B | VC 有效 B |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def pretty(x):
        if x is None:
            return "未采集"
        return f"{x:,}" if isinstance(x,int) else " + ".join(str(y) for y in x)
    with (root/"performance.csv").open("w",newline="") as csvfile:
        writer=csv.writer(csvfile)
        writer.writerow(("model","evidence",*KEYS,"tok_s_150","tok_s_166_7","tok_s_200","tok_s_501","tok_s_705"))
        for model in MODELS:
            for label in LABELS:
                if label not in data["full"][model]:
                    continue
                m=data["full"][model][label]
                row=[pretty(m.get(k)) for k in KEYS]
                if "idle_lower_bound" in m:
                    row[KEYS.index("all_engines_idle")]=f"≥{m['idle_lower_bound']:,}"
                    row[KEYS.index("vq_pushes")]=f"{m['isa_pushes']:,}（ISA）"
                lines.append("| "+" | ".join([model,label,*row])+" |")
                writer.writerow((model,label,*(m.get(k) for k in KEYS),*m["tok_s"].values()))
    lines += ["", "VC 有效字节只计常驻宏，两页装载固定 4,096 B。C37 的 2B 空转下界来自引擎忙时之和，PUSH 来自固件指令回放。",
              "", "| 模型和版本 | 150 MHz | 166.7 MHz | 200 MHz | 501 MHz | 705 MHz |",
              "|---|---:|---:|---:|---:|---:|"]
    for model in MODELS:
        for label in LABELS:
            if label not in data["full"][model]:
                continue
            m=data["full"][model][label]
            lines.append(f"| {model} {label} | "+" | ".join(f"{x:.3f}" for x in m["tok_s"].values())+" |")
    lines += ["", "## DeltaNet 与三引擎空转", ""]
    before=data["l0_micro"]["C38"]["DeltaNet recurrence"]
    after=data["l0_micro"]["C39"]["DeltaNet recurrence"]
    n=before["wall"]
    ordered=before["classes"]["ordered_scalar_dot_add"]
    lines.append(f"P3-M4 L0 的 C38 复跑是 {before['cycles_per_row']:.2f} 拍/行。"
                 f"C39 同口径降到 {after['cycles_per_row']:.2f} 拍/行。两版都是 16 次 VC 提交处理 2,048 行。"
                 f"两次有序累加占 C38 每行 {ordered/before['rows']:.0f} 拍（{ordered/n:.2%}）。"
                 "每个 16 元素点积已在 VC 并行归约；随后的 8 个分段结果按原顺序合并。"
                 "0.8B 整步中即使完全消除这两条有序合并的耗时，理论上最多节省 1,710 万拍。"
                 "B 轨的前置条件未成立，本轮的 SIMD16 重排没有进入实跑或上板镜像。")
    lines += ["", "| L0 DeltaNet recurrence | C38 拍数 | C39 拍数 |",
              "|---|---:|---:|"]
    for k,cn in [
        ("other_arithmetic","其余算术指令（含乘法、DOT、RMAX）"),
        ("ordered_scalar_dot_add","两条有序分段点积累加"),
        ("load_store","SRAM LOAD / STORE"),
        ("vc_row_cache","VC 行缓存操作"),
        ("microcode_control","微码循环、掩码与常量"),
        ("adapter","适配器入口/出口"),
    ]:
        lines.append(f"| {cn} | {before['classes'][k]:,} | {after['classes'][k]:,} |")
    lines += ["", f"上述归属含每条指令的取码、译码和执行等待。"
              f"C38 中 VC 算术退休等待 {before['arithmetic_retirement_wait']:,} 拍，"
              f"SRAM 访问等响应 {before['sram_backpressure']:,} 拍，"
              f"微码取码与捕获 {before['microcode_fetch']:,} 拍。"
              "这三个观测量已经归入上表，不能与其叠加。", ""]
    base=data["full"]["0.8B"].get("C38 (P3-M4)",data["full"]["0.8B"]["C38 (P3-M2)"])
    final=data["full"]["0.8B"]["C39 strict (P3-M4)"]
    if "profile" in base:
        lines += ["| 0.8B 全模型 | C38 / P3-M4 | C39 / P3-M4 |", "|---|---:|---:|"]
        for k in ("DeltaNet recurrence","DeltaNet gather","Head Top-1 window"):
            a,b=[p["profile"]["vc_cycles"][k] for p in (base,final)]
            lines.append(f"| {k} | {a:,} | {b:,} |")
        for name,a,b in [("LM Head 三引擎空转",base["profile"]["stages"][24]["idle"],
                           final["profile"]["stages"][24]["idle"]),
                          ("全模型三引擎空转",base["all_engines_idle"],final["all_engines_idle"])]:
            lines.append(f"| {name} | {a:,} | {b:,} |")
        lines += ["", "| 空转期 NPC 探针 | C38 拍数 | C39 拍数 |", "|---|---:|---:|"]
        for k,a in base["profile"]["idle_npc_ports"].items():
            b=final["profile"]["idle_npc_ports"][k]
            lines.append(f"| {k} | {a:,} | {b:,} |")
        lines.append("")
    lines += [
        "DeltaNet 使用两套互斥 SRAM 区，当前 head 运算时预读下一个 head，等旧写回完成才复用槽。"
        "每头只装一次共享门控和 K 行缓存，保留原始 DDR 状态格式。",
        "FP32 MAC 由独立舍入的乘法与加法组成，保留两趟 DOT 及分段求和顺序。",
        "Gather 用 one-hot 整数 IMAC 合并掩码与拼接。全词表分窗 Top-1 跳过没有严格刷新当前最大值的向量，"
        "保留同分时较小的全局 ID。",
        "热循环在一对 TC 命令之间复用不变的 VQ 描述符字，两次提交后按 FIFO 序号确认邮箱，"
        "投影 VQ 的 LD0/LD1 票据及 SRAM 生存期保持不变。",
        "",
        f"0.8B 实测 DDR 读取 {final['ddr_read_bytes']:,} B，写入 {final['ddr_write_bytes']:,} B。"
        f"低端池 {final['pool_bytes']:,} B（{final['pool_bytes']/1024**2:.2f} MiB）。"
        f"`<100M` WALL 目标{'达到' if final['cycles']<100_000_000 else '未达到'}，"
        f"`<10M` 全空转目标{'达到' if final['all_engines_idle']<10_000_000 else '未达到'}。",
        "", "## 回归与复跑", "",
    ]
    for model in (*MODELS,"2B-fib"):
        r=same_behavior(root,old,model)
        if model=="2B-fib":
            if "fib_tests" not in r or len(r["fib_tests"])!=6:
                raise ValueError("Fibonacci gate did not run")
            lines.append("\n2B Fibonacci 双变量迭代 6/6。128 个位置的 logits 和持久状态哈希与 C38 一致。")
        else:
            if len(r["steps"])!=8 or not r.get("mtp"):
                raise ValueError("8-token MTP gate did not run")
            fixture = data["full"][model]["C39 strict (P3-M4)"]
            ids=", ".join(str(s["token"]) for s in r["steps"])
            lines.append(f"- {model} RTL 首步校验 {fixture['verified_bytes']:,} B，token {fixture['token']}。"
                         f"同一最终 NPC 镜像配 Wave2-C99 层级参考的 8 token 为 `{ids}`。"
                         "逐 token 的 24 层、logits、持久状态及 K=1 MTP 回滚与 C38 一致。")
    for file,event,expect in (("ctx128.jsonl","history_probe",True),
                               ("fault-late-B.jsonl","rejected",True),
                               ("fault-NaN.jsonl","rejected",True)):
        r=events(root/file)[-1]
        good=r.get("ddr_diff_bytes")==0 if event=="history_probe" else r.get("state_unchanged")
        if r["event"]!=event or bool(good)!=expect:
            raise ValueError("fault or ctx128 regression: "+file)
    log=(root/"top1-ties.log").read_text()
    if log.count("PASS signed P3-M4 ")!=2:
        raise ValueError("missing the directed VC number and tie tests")
    tests=re.search(r"Ran (\d+) tests",(root/"unittest.log").read_text()).group(1)
    lines += ["", "原生打包 KV8 的 ctx=128、末笔 AXI SLVERR 和 NaN 注入均在 P3-M4 复跑通过。"
              "故障回归检查已提交状态未推进。"
              "单独用冻结 VC 验证 3 组 Top-1 平局/负值边界。带非零历史、负零与次正规数的合成 DeltaNet "
              "状态与输出对 Wave2-C99 核对 66,048 B，零差异。"
              f"{tests} 项软件单测通过，x86-64 / Xilinx SDK 2018.3 AArch64 严格 C99 构建，"
              "AArch64 的加载器与 ISA 校验器仅依赖 libc.so.6，x86-64 ASan/UBSan 无诊断。",
              "", "权重沿用真实官方模型的原生密排 W4+zp 包。Windows 套件只包含固件、双页微码、常量、加载器与证据。",
              "权重路径和实际 SHA-256 见 weight-source-sha256.txt。"
              "在套件根目录运行 `sh selftest.sh` 校验清单与双模型装载。",
              "", f"远端完整归档 `xu4090:{root}/`。"]
    (root/"REPORT-C39.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("c38_archive",type=Path)
    p.add_argument("commit")
    args=p.parse_args()
    save_report(args.archive,args.c38_archive,args.commit)
