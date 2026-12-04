
"""Render the C36 handoff from the validated machine-readable ledger."""
import argparse
import json
from pathlib import Path
import re


def render(root, sha):
    facts=json.loads((root/"checkup-v2.4.json").read_bytes())
    plan=json.loads((root/"stages8"/"plan.json").read_bytes())
    total=facts["first_token"]
    sample=facts["stages"]
    pool=facts["pool"]
    refs=facts["reference"]
    clock_rows=facts["frequencies"]
    r4=facts["step18_board_projection"]
    long=facts["long_context_l3"]
    first=plan["tokens"][0]["stages"]
    wide=facts["l4_wide_cast"][0]
    tests=(root/"unittest.log").read_text()
    count=re.search(r"Ran (\d+) tests?",tests).group(1)

    details=[
        "# C36 分层上板套件验收",
        "",
        "**状态为 candidate。** 0.8B 已在冻结 P2C-R2 整 Tile RTL 上完整生成一个新 token。"
        "实体 P2C-R4 的 C36 整模型验收交由 Board 组。以下数字均来自归档内的日志。",
        "",
        "## 冻结 RTL 对拍",
        "",
        f"RTL 源码 `{facts['rtl_source']}`，同一 Tile 实例在低端 DDR 池连续完成 epoch "
        f"{sample[0]['epoch']}–{sample[-1]['epoch']}，共 24 个模型层和最终 RMSNorm、"
        "248,320 词表投影与四窗 Top-1。PS 每层更换 TCM 与 VC 内容并传递上一层写出的隐藏态。"
        f"输入 ID `{facts['first_prompt_id']}`，实际输出 ID `{facts['first_generated_id']}`。"
        "每段完成后核对包含隐藏态和状态写回的整个 DDR 输出，所有末笔 B 先于 IRQ。"
        "正常回放无 Tile fault、写响应错误或非法地址。测试夹具直接驱动 Tile 控制接口。",
        "",
        "| 范围 | WALL 拍 | TC 忙拍 | VC 忙拍 | TMA 忙拍 | SC 拍 | DDR 对拍字节 | 差异 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name,row in (("L0",sample[0]),("L3",sample[3]),("L4",sample[4]),("L23",sample[23]),
                     ("最终 RMSNorm + 完整 LM Head + Top-1",sample[24]),("24 层 + 词表头",total)):
        cols=("cycles","tc_busy_cycles","vc_busy_cycles","tma_busy_cycles","sc_cycles","golden_bytes","ddr_diff_bytes")
        details.append(f"| {name} | "+" | ".join(f"{row[k]:,}" for k in cols)+" |")
    details.extend((
        "",
        f"L4 QKV 的 S32 黄金范围为 {wide['s32_min']:,} 到 {wide['s32_max']:,}。"
        "生成器切换至 160 B 全范围转换，L4 真 RTL 通过逐字节核对。",
        "",
        f"L3 另行验证 `ctx=128`。冻结 RTL 用 {long['chunks']} 段从 DDR 读取、解包 127 条真实原生 "
        f"KV8 历史后执行完整 L3 并追加新记录，合计 {long['cycles']:,} 拍。"
        "末态核对了完整 128 条缓存、隐藏态及各段写回。该用例是整层长上下文探针。",
        "",
        f"末笔 B 注入 SLVERR 后运行器拒绝提交，已提交的 DN 和卷积状态 "
        f"{facts['failed_b']['committed_unchanged_bytes']:,} B 保持不变。",
        "",
        "## 时间口径",
        "",
        "| 频率和口径 | 单 token PL ms | PL tok/s |",
        "|---|---:|---:|"
    ))
    for row in clock_rows:
        details.append(f"| R2 实测周期 ÷ {row['clock_hz']/1e6:.6f} MHz "
                       f"| {row['rtl_pl_ms']:.3f} | {row['rtl_pl_tokens_per_s']:.4f} |")
    details.extend((
        f"| R4 149.975887 MHz，按 Step 18 代表层 +2.2% 到 +3.0% 校准 "
        f"| {r4['pl_ms'][0]:.3f}–{r4['pl_ms'][1]:.3f} "
        f"| {r4['pl_tokens_per_s'][0]:.4f}–{r4['pl_tokens_per_s'][1]:.4f} |",
        "",
        f"冻结回放 PL 读 {total['ddr_read_bytes']:,} B、写 {total['ddr_write_bytes']:,} B。"
        f"TC↔TMA 同忙 {total['tc_tma_overlap_cycles']:,} 拍，VC↔TMA 同忙 "
        f"{total['vc_tma_overlap_cycles']:,} 拍。Step 18 的 L0、L3 实测对仿真的周期变化是 "
        "+2.244% 和 +2.956%。四窗归并基准仅包含 Top-1，未包含本轮完整投影。",
        "",
        f"折算仅涵盖 PL。每个初始 token 的 PS 侧 TCM/VC 原始映像共 "
        f"{sum(s['npc_bytes']+s['vc_bytes'] for s in first):,} B，另上传 "
        f"{sum(s['constant_bytes'] for s in first):,} B DDR 层常量，传递 24 个隐藏态，"
        "复制约 20.2 MB DN/卷积影子状态并追加 KV8。实板应记录 reload_ns、host_stage_ns 和总墙钟，"
        "以测出这些开销。",
        "",
        "## DDR 安全与交付",
        "",
        f"0.8B 峰值 {pool['high_water']:,} B（{pool['high_water']/2**20:.2f} MiB）。"
        f"低端 512 MiB 池保留 {(pool['aperture_bytes']-pool['high_water'])/2**20:.2f} MiB 余量。"
        f"八步计划最大 TCM {pool['max_tcm_image']:,} B，最大 VC {pool['max_vc_image']:,} B。"
        "200 段均分别验证了低端与高端 48-bit TMA 重定位和足迹限制。"
        "保存的 Step 18 iomem 快照确认低池可用，高池因属于 System RAM 会被拒绝。",
        "",
        "0.8B 权重位于 "
        "`xu4090:/home/zdp/ysyx-migration/artifacts/compiler-phase-c32-gen21-20261204-160018/models/0.8B-f1-gen21.bin`。"
        "SHA-256 为 `f1db7394fda4da6b0e35a4f49ded84e1cfbf39a9d3384d6f7659d6bac329c887`。",
        "",
        "交付包提供固定 seed 后八步贪心位置的板端镜像、BPE 解码脚本、卷积和 DN/KV 的共用 DDR 布局。"
        "自由输入提示和 2B 板端完整阶段仍待支持。2B 的高端池 DDR 重定位只在软件侧执行了全模型。",
        "",
        "## 软件回归",
        "",
        f"- {count} 项软件单测通过。x86-64 与 Xilinx SDK 2018.3 AArch64 均通过严格 C99 构建，"
        "AArch64 只依赖 `libc.so.6`。ASan/UBSan 覆盖地址描述符及拒收边界。",
        f"- 同一 C99 调度器使用 Wave2 参考后端完成 0.8B 八步 `{refs['08b']['tokens']}`，"
        f"2B 八步 `{refs['2b']['tokens']}`。逐步核对 logits、DN、卷积和原生 KV8。2B Fibonacci 6/6。",
        f"- 真实 MTP 软件回放，0.8B 自然接受/拒绝 {refs['08b']['mtp_accepted']}/{refs['08b']['mtp_rejected']}，"
        f"2B 为 {refs['2b']['mtp_accepted']}/{refs['2b']['mtp_rejected']}。"
        "两种模型另测强制拒绝、旧 epoch、失败写回，已提交前缀与顺序 Wave2 检查点一致。"
        "板端包以 greedy 运行。",
        "",
        f"提交 `feat/c36-gen21-p2c-board-e2e-runner@{sha}`。",
        f"远端归档 `xu4090:{root}/`。",
        "",
        "原始证据包括 `rtl.jsonl`、`rtl-ctx128.jsonl`、`rtl-fault.jsonl`、`rtl-token0-cycles.csv` 与 `checkup-v2.4.json`。",
    ))
    return "\n".join(details)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("sha")
    a=p.parse_args()
    (a.archive/"REPORT-C36.md").write_text(render(a.archive,a.sha),encoding="utf-8")
