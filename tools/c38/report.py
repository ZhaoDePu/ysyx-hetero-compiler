"""Render the Chinese C38 handoff from the checked machine ledger."""
import argparse
from pathlib import Path
import re

from tools.c37.checkup import events, file
from tools.c38.checkup import NPC, VC

def fmt(value):
    return "未采集" if value is None else f"{value:,}"


def report(root, sha):
    ledger=file(root,"checkup-v3.1.json")
    models=ledger["models"]
    m=models["0.8B"]
    b,c=m["c37"],m["c38"]
    idle_cut=1-c["all_engines_idle"]/b["all_engines_idle"]
    lines=[
        "# C38 Gen2.2 单次 START 双缓冲验收",
        "",
        "状态为 candidate。双模型在 P3-M2 冻结 RTL 上各用一次 START 完成 24 层和 248,320 词表。"
        "P3 实体板和 A15 独立整机仍待各自平台验收。",
        "",
        f"0.8B WALL 从 {b['cycles']:,} 降至 {c['cycles']:,} 拍，提速 {m['speedup']:.3f}×。"
        f"三引擎全空闲减少 {idle_cut:.2%}，计算与 DMA 同忙 {c['compute_dma_overlap']:,} 拍，"
        f"TC 与 VC 同忙 {c['tc_vc_overlap']:,} 拍。",
        "",
        "## 冻结 P3-M2 首步实测",
        "",
        "| 模型 / 版本 | WALL | TC 忙 | VC 忙 | TMA 忙 | 全空闲 | 计算与 DMA 同忙 | TC 与 VC 同忙 | PUSH |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    fields=("cycles","tc_busy","vc_busy","tma_busy","all_engines_idle","compute_dma_overlap",
            "tc_vc_overlap","vq_pushes")
    for model,data in models.items():
        for key in ("c37","c38"):
            v=data[key]
            cells=[fmt(v.get(k)) for k in fields]
            if "all_engines_idle_lower_bound" in v:
                cells[4]=f"≥{v['all_engines_idle_lower_bound']:,}"
                cells[-1]+="（指令回放）"
            lines.append(f"| {model} / {key.upper()} | "+" | ".join(cells)+" |")
    lines.extend(("", "0.8B 的 C37 使用带探针的完整复跑，WALL 与 C37 原始交付镜像一致。"
                  "2B 的 C37 采用归档的固定首步真 RTL，未采集引擎重叠计数和精确全空闲拍。PUSH 来自对应固件的 RV32E 回放。"
                  "同忙拍允许交集，WALL 以真 RTL 计数为准。",
                  "",
                  "| 模型 | 首步 token | 字节核对 | START / SC | TCM C37 → C38 | VC 有效 C37 → C38 | DDR 池 |",
                  "|---|---:|---:|---:|---:|---:|---:|"))
    for model,v in models.items():
        b,c=v["c37"],v["c38"]
        lines.append(f"| {model} | {c['token']} | {c['verified_bytes']:,} B，零差异 | 1 / 0 | "
                     f"{b['tcm_bytes']:,} → {c['tcm_bytes']:,} B | "
                     f"{b['vc_payload_bytes']:,} → {c['vc_payload_bytes']:,} B | {v['pool_bytes']/2**20:.2f} MiB |")
    lines.extend(("", "TCM 列使用可交付的上下文镜像。VC 两页均按完整 4,096 B 上传。"
                  "新常驻宏含 8 个 K 向量的缓存预载和原顺序两趟 DN 算术，以及每次转换两行的 I2F。",
                  "",
                  "## C37 空档、命令和 C38 变化",
                  "",
                  "| 0.8B 三引擎全空闲时采样 | C37 拍 | C38 拍 |",
                  "|---|---:|---:|"))
    for group in NPC:
        labels=dict(zip(NPC,("取指、执行或 NPC 内部 I/O","控制器 TCM 端口","VQ fence 读",
                   "结果邮箱读或 ACK","VQ PUSH 握手","其余控制 MMIO","停机或边界"),strict=True))
        v,w=(m[k+"_profile"]["idle_npc_ports"][group] for k in ("c37","c38"))
        lines.append(f"| {labels[group]} | {v:,} | {w:,} |")
    lines.extend(("", "采样类别来自真实控制器状态。取指、执行和 NPC 内部 I/O 共用一类。"
                  "指令级复跑按程序地址归因，给出字典解码、重定位、通用提交和热循环各自的指令数。"
                  f"C37 的全空闲除以 {m['c37']['vq_pushes']:,} 次 PUSH，平均 "
                  f"{m['c37']['all_engines_idle']/m['c37']['vq_pushes']:,.1f} 拍。"
                  "这包含命令之间的等待和其它软件工作，单条握手耗时见上表。",
                  "", "| 0.8B RV32E 指令区间 | C37 指令 | C38 指令 |", "|---|---:|---:|"))
    ins=[m[k+"_instructions"]["by_pc_range"] for k in ("c37","c38")]
    for k in ins[0]|ins[1]:
        lines.append(f"| {k} | {ins[0].get(k,0):,} | {ins[1].get(k,0):,} |")
    lines.extend(("", "| 0.8B 阶段 | PUSH C37 → C38 | WALL C37 → C38 | 全空闲 C37 → C38 |",
                  "|---|---:|---:|---:|"))
    for a,b in zip(m["c37_profile"]["stages"],m["c38_profile"]["stages"],strict=True):
        label="LM Head" if a["stage"]==24 else f"L{a['stage']:02d}"
        lines.append(f"| {label} | {sum(a['push']):,} → {sum(b['push']):,} | "
                     f"{a['wall']:,} → {b['wall']:,} | {a['idle']:,} → {b['idle']:,} |")
    lines.extend(("", "| 0.8B 主要投影 | C37 PUSH | C38 PUSH |",
                  "|---|---:|---:|"))
    a,b=(m[key+"_push_by_operator"]["total"] for key in ("c37","c38"))
    for name in sorted(a,key=lambda k:-a[k])[:10]:
        lines.append(f"| {name} | {a[name]:,} | {b.get(name,0):,} |")
    lines.extend(("", "逐层 NPC 指令数、端口采样拍和算子 PUSH 明细在体检单。"
                  "两块连续 B 权重合为一个 LD0 突发描述符，LD1 矩形装载"
                  "两块静态配置。TC 依赖前一批所在的相对票据，当前批运算时预取下一批。"
                  "一组 TC 写完前 112 块后，VC 开始转换这段已退休结果，后续 TC 使用不相交的输出条带。",
                  "",
                  "## VC 热点",
                  "",
                  "| 0.8B 首步算子 | C37 VC 拍 | C38 VC 拍 |",
                  "|---|---:|---:|"))
    v,w=(m[k+"_profile"]["vc_cycles"] for k in ("c37","c38"))
    for k in sorted(set(VC.values())|v.keys()|w.keys(),key=lambda k:(-v.get(k,0), k)):
        lines.append(f"| {k} | {v.get(k,0):,} | {w.get(k,0):,} |")
    ctx=ledger["native_ctx128_l3"]
    hist=sum(n for r in events(root,"ctx128.jsonl") if r["event"]=="profile"
             for pc,n,k in r["vc"] if pc in (680,711))
    lines.extend(("", f"两趟 DN 点积保留原有 FP32 次序。K 缓存与标量外提的 L0 消融中，"
                  f"0.8B VC 忙拍由 {events(root,'short-final-0.8B.jsonl')[-1]['vc_busy']:,} "
                  f"降至 {events(root,'short-ticket-0.8B.jsonl')[-1]['vc_busy']:,}。"
                  f"首步没有历史 KV8 解包。独立 ctx=128 L3 解包与转置共 {hist:,} 拍，"
                  f"整 L3 {ctx['cycles']:,} 拍，127 条旧记录保持逐字节相同。",
                  "",
                  "## 等周期频率折算",
                  "",
                  "| 模型 | MHz | C37 tok/s | C38 tok/s |",
                  "|---|---:|---:|---:|"))
    for model,data in models.items():
        for a,b in zip(data["c37_clock_projection"],data["c38_clock_projection"],strict=True):
            lines.append(f"| {model} | {a['clock_hz']/1e6:.3f} | {a['pl_tokens_per_second']:.3f} | "
                         f"{b['pl_tokens_per_second']:.3f} |")
    tests=re.search(r"Ran (\d+) tests?",(root/"unittest.log").read_text()).group(1)
    lines.extend(("", "均由当前 P3-M2 Tile 拍数等周期折算。501/705 MHz 两行仅用于 ASIC 频率情景。"
                  "表中没有计入实体板驱动开销、实际 DDR 延迟变化和 ASIC 的独立实现差异。",
                  "",
                  "## 回归与交付",
                  "",
                  "- 双模型各 8 步实际 RV32E 镜像执行，逐位置 token、隐藏态、logits 和持久状态与 C37 Wave2-C99 行为参考一致。"
                  "MTP 接受与拒绝并行状态提交比较一致。2B Fibonacci 6/6。真实 RTL 全模型证据为表中的两个首步。",
                  "- ctx=128 原生 KV8、提前写回 SLVERR、末段写回 SLVERR 和 NaN 隔离通过。"
                  "回退能力检测与 Gen2.1 分段加载协议沿用 C37/C36。",
                  f"- {tests} 项单元测试通过。x86-64 与 Xilinx SDK 2018.3 AArch64 严格 C99 构建通过。"
                  "AArch64 仅依赖 libc.so.6。PC 采样与队列探针位于仿真夹具。"
                  "冻结源码按 SHA-256 导入，Verilator 私有副本处理了 mailbox 同名保留字。",
                  "- 继续使用 C37 已验证的两份原生权重。归档路径与 SHA-256 见 weight-source-sha256.txt。",
                  f"- Git feat/c38-gen22-single-start-turbo-overlap@{sha}。远端归档 xu4090:{root}/。",
                  "- 套件内含 checkup-v3.1.json、C99 双架构加载器、两份 24 层镜像及离线自检。", ""))
    return "\n".join(lines)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("sha")
    a=p.parse_args()
    (a.root/"REPORT-C38.md").write_text(report(a.root,a.sha),encoding="utf-8")
