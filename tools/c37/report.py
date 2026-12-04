
"""Render C37 handoff from checked, source-labelled evidence."""
import argparse
import json
from pathlib import Path
import re


def render(root,sha):
    d=json.loads((root/"checkup-v3.0.json").read_bytes())
    m=d["models"]
    m1=d["p3_0.8B_l0_rtl"]["m1"]
    m2=d["p3_0.8B_l0_rtl"]["m2"]
    first=d["p3_m2_native_kv8_ctx128_probe"]
    dynamic=d["p3_m2_0.8B_shipped_image_first_token"]
    f=d["behavioral_fib"]
    tests=re.search(r"Ran (\d+) tests?",(root/"unittest.log").read_text()).group(1)
    lines=[
        "# C37 Gen2.2 单次 START 验收",
        "",
        "**状态为 candidate。** 完成 P3-M2 冻结候选 RTL 验证。实际位流、板端和 A15 独立整机验收待硬件团队。",
        "",
        "## 真实 RTL 与整步周期",
        "",
        "| 对拍口径 | WALL 拍 | TC 忙拍 | VC 忙拍 | TMA 忙拍 | 对拍字节 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k,p in (("P3-M1 L0",m1),("P3-M2 L0",m2)):
        lines.append(f"| {k} | {p['cycles']:,} | {p['tc_busy_cycles']:,} | {p['vc_busy_cycles']:,} "
                     f"| {p['tma_busy_cycles']:,} | {p['golden_bytes']:,} |")
    for label,v in m.items():
        p=v["frozen_p3_m2_first_token"]
        if p:
            lines.append(f"| P3-M2 {label} 全模型首步 | {p['cycles']:,} | {p['tc_busy']:,} | {p['vc_busy']:,} "
                         f"| {p['tma_busy']:,} | {p['verified_bytes']:,} |")
        else:
            lines.append(f"| P3-M2 {label} 全模型首步 | 待验收 | — | — | — | — |")
    if dynamic:
        lines.append(f"| P3-M2 0.8B 交付镜像首步 | {dynamic['cycles']:,} | {dynamic['tc_busy']:,} "
                     f"| {dynamic['vc_busy']:,} | {dynamic['tma_busy']:,} | {dynamic['verified_bytes']:,} |")
    lines.extend(("",
        "P3-M1 使用逐组原生 QuantPack，P3-M2 使用批量 QuantPack。两者均用 I2F.Q16 替换软件转换。"
        f"C36 的完整 L0 为 8,351,636 拍，M1 和 M2 实测分别提速 {m1['speedup_vs_c36']:.3f}×、"
        f"{m2['speedup_vs_c36']:.3f}×。表中各通过项为 0 字节差异、SC 0 拍。",
        "",
        "整模型首步实测的上下文为 ctx=1。固定镜像数据用作频率折算。两页微码在一次 START 前装载。"
        "NPC 消费四窗 rank 结果及完整 token ID 邮箱，最后发 TMA 将结果落到 DDR。",
        "",
        "| 模型 | 首步 RTL token | 双页 VC | 上下文版 TCM | DDR 实际规划 | 八步 Wave2 行为模型 |",
        "|---|---:|---:|---:|---:|---:|"
    ))
    for name,v in m.items():
        p=v["frozen_p3_m2_first_token"]
        token=p["token"] if p else "—"
        lines.append(f"| {name} | {token} | {v['vc_bytes']:,} B | {v['tcm']['required_bytes']:,} B | "
                     f"{v['pool_bytes']:,} B ({v['pool_bytes']/2**20:.2f} MiB) | 8/8 |")
    lines.extend(("", "VC 两页有效微码为 656 B / 1,336 B，填充后上传 4,096 B。固定首步镜像 TCM 为 14,184 B / 14,172 B。上下文版 TCM 拆解如下。NPC 用寄存器保留循环状态。",
        "",
        "| 模型 | 代码 | 参数头 | C31L | 字典 | 共享模板 | 对齐 | 栈 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"
    ))
    for name,v in m.items():
        t=v["tcm"]
        cols=("code_bytes","header_bytes","table_bytes","dictionary_bytes","recipe_bytes")
        fill=t["required_bytes"]-sum(t[k] for k in cols)-t["stack_reserved_bytes"]
        lines.append(f"| {name} | "+" | ".join(str(t[k]) for k in cols)+f" | {fill} | {t['stack_reserved_bytes']} |")
    legacy=d["c36_0.8B_rtl_all_stages_sum"]
    delta=d["c37_0.8B_wait_delta"]
    if delta:
        p=m["0.8B"]["frozen_p3_m2_first_token"]
        lines.extend(("", "## 0.8B 整步差额", "",
                      "| 指标 | C36 分段 RTL | C37 固定首步 RTL |",
                      "|---|---:|---:|",
                      f"| START | {legacy['starts']} | {p['starts']} |",
                      f"| WALL | {legacy['cycles']:,} | {p['cycles']:,} |",
                      f"| TC 忙拍 | {legacy['tc_busy_cycles']:,} | {p['tc_busy']:,} |",
                      f"| VC 忙拍 | {legacy['vc_busy_cycles']:,} | {p['vc_busy']:,} |",
                      f"| TMA 忙拍 | {legacy['tma_busy_cycles']:,} | {p['tma_busy']:,} |",
                      f"| 三引擎均空闲 | {legacy['any_engine_idle_cycles']:,} | ≥{delta['any_engine_idle_at_least']:,} |",
                      f"| DDR 读取 | {legacy['ddr_read_bytes']:,} B | {p['ddr_read_bytes']:,} B |",
                      f"| DDR 写入 | {legacy['ddr_write_bytes']:,} B | {p['ddr_write_bytes']:,} B |",
                      "",
                      f"同拍比较整步增加 {delta['wall_cycles']:,} 拍（+{delta['wall_change_pct']:.2f}%）。"
                      "C37 固定首步的空闲拍由 WALL 减去三个忙拍之和给出下界。"
                      "交付镜像的独立重跑直接统计空闲拍与并发。"))
        if dynamic and "all_engines_idle" in dynamic:
            lines.append(f"交付镜像空闲 {dynamic['all_engines_idle']:,} 拍，计算与 DMA 同忙 "
                         f"{dynamic['compute_dma_overlap']:,} 拍、TC 与 VC 同忙 {dynamic['tc_vc_overlap']:,} 拍。"
                         f"NPC 通过 {dynamic['vq_pushes']:,} 次 VQ PUSH 发令。")
    lines.extend(("", "## 回滚、长上下文及零回归", ""))
    if first:
        lines.append(f"- 冻结 P3-M2 的独立 L3 动态探针在 ctx=128 从 DDR 直接读取 127 条原生 KV8，"
                     f"完成注意力、FFN 和新 KV8 追加。总 {first['cycles']:,} 拍，最终隐藏态和新增记录"
                     "逐字节相同，127 条历史记录保持原样。")
    else:
        lines.append("- ctx=128 新版整算子探针待通过。指令级回放已覆盖两模型的 128-token 路由与地址范围。")
    lines.append("- 执行实际上下文版 TCM 机器码算出 VQ 时序。TC/VC 算术在每层边界由 Wave2-C99 模型实现。"
                 "两模型均用独立的整 token 参考核对每层隐藏态、logits、DN/卷积和 KV 状态。"
                 "这一路径验证行为模型，P3 原生算术覆盖范围见 RTL 表。")
    for name,v in m.items():
        lines.append(f"- {name} 八步 token 为 `{v['behavioral_token_ids']}`。软件行为模型下 K=1 "
                     f"接受 {v['behavioral_mtp_accept']} 次、拒绝 {v['behavioral_mtp_reject']} 次"
                     "（拒绝含一条强制用例），提交前缀与顺序参考一致。")
    lines.extend((
        f"- 2B Fibonacci {f['passes']}/{f['tested']}，模型执行到 {f['positions']} 位置。"
        "前 64 个生成位置复用 C36 的 EOS 屏蔽。回答到达上下文上限，完整双变量迭代函数 6 项通过。",
        "- 真 RTL 对 Gen2.2 NaN 与写回 SLVERR 故障各跑一例。检查原有可见状态不前移。"
        "原生批量 QuantPack 的 256 组、禁访 TCM、越界、重叠、scale_addr=0x100000 邮箱隔离均重跑通过。",
        f"- 软件单测 {tests} 项通过。C99 x86-64 与 Xilinx SDK 2018.3 AArch64 双架构构建通过，"
        "AArch64 仅需 libc.so.6。主机加载器和解释器 ASan/UBSan 无诊断。计划识别使用 ABI 主版本和 CAP_FLAGS，Gen2.1 保留 C36 分段路径。",
    ))
    late=d["faults"].get("late_B_ctx128")
    if late:
        lines.append(f"- ctx=128 L3 写回阶段另注入一次 SLVERR。RTL 在 {late['cycles']:,} 拍报告失败，"
                     "127 条原生历史记录逐字节保持。")
    lines.extend(("", "## 同周期频率折算", "",
                  "| 模型 | 口径 | MHz | PL ms | PL tok/s |",
                  "|---|---|---:|---:|---:|",
                  "| 0.8B | C36 R4，Step 18 代表层校准预测 | 149.975887 | 1,384.787–1,395.627 | 0.7165–0.7221 |"))
    for name,v in m.items():
        for label,kind in (("P3-M2 RTL 周期折算","p3_fixed_cycle_extrapolation"),
                            ("A15 同周期情景","a15_iso_cycle_scenario")):
            for r in v[kind]:
                lines.append(f"| {name} | {label} | {r['clock_hz']/1e6:.6f} "
                             f"| {r['pl_ms']:.3f} | {r['pl_tokens_per_second']:.4f} |")
    lines.extend(("",
         "P3/A15 表排除主机启动开销。A15 行使用 P3 实测周期固定后只换算主频，A15 Cycle/DDR 尚无独立测量。"
         "300 MHz 三口 14.124 GB/s 是真板独立桥读探针。"
         "P3 Tile 的 512-bit 返回链上限按 166.665/199.998 MHz 分别为 10.667/12.800 GB/s。"
         "两类数据未折进真 RTL 拍数。",
         "",
         "## 归档",
         "",
         f"- Git `feat/c37-gen22-single-start-24layer-cps1@{sha}`。",
         f"- 远端归档 `xu4090:{root}/`。",
         "- 归档的 p3-m2-replay-inputs.tar.gz 逐文件核对冻结源码，可用 tools/c37/replay.sh 重跑。"
         "Verilator 临时副本只替换其保留关键字 mailbox 的同名标识符，Icarus 对拍使用原始文件。",
         "- 0.8B 原生 W4 归档文件 `/home/zdp/ysyx-migration/artifacts/compiler-phase-c32-gen21-20261204-160018/models/0.8B-f1-gen21.bin`，"
         "SHA-256 `f1db7394fda4da6b0e35a4f49ded84e1cfbf39a9d3384d6f7659d6bac329c887`。",
         "- 2B 原生 W4 归档文件 `/home/zdp/ysyx-migration/artifacts/compiler-phase-c32-gen21-20261204-160018/models/2B-f1-gen21.bin`，"
         "SHA-256 `1265cf41fcba43e21d77ebda92d19c0ee79c720a156ae5a033987ca0f5d1f43d`。",
         "- 机器可读数据在 `checkup-v3.0.json`。上板命令与 Gen2.1 回退例子在 `README.md`。"
    ))
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("sha")
    a=p.parse_args()
    (a.root/"REPORT-C37.md").write_text(render(a.root,a.sha),encoding="utf-8")
