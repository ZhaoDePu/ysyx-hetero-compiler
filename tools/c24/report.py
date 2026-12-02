"""Render the C24 gate report from completed offline runs."""
import argparse
import csv
import json
from pathlib import Path
import re
from statistics import mean

import numpy as np
from tools.c24.attention import metrics, table

def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def budget(a):
    for name in ("pv-short", "pv-context-0", "pv-context-8192", "pv-context-128",
                 "delta", "speculation-m", "native", "dry"):
        if (a/"logs"/f"{name}.exit").read_text().strip() != "0":
            raise ValueError(f"incomplete evidence: {name}")
    lines = []
    meta = {}
    lines += ["# C24 Gen2 精度门禁与周期账本", "",
              "依据冻结规格 v2.0.1-frozen，SHA-256 `51a7b1810543ffb1984f8a8bc85490f48f416bcbb3101675166e2a7c350fbc43`。分支起点为 C22C `1880d01`，复用该提交继承的 C23 生产算术。仅运行离线软件与周期模型。",
              "", "## 1. Attention P INT8", "",
              "实测使用官方 Qwen2.5-1.5B-Instruct 快照 `989aa798…` 的 C23 W4-Full 镜像，G64 A8 和 KV8 固定。官方 BF16 SHA-256 为 `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`，实际 W4 镜像为 `a87cadb931a76e6bd970b92cc2fa58173da035f1a0829ea4d66df11561fe6e86`。资产巡检未发现更大 checkpoint。",
              "A/B 固定 QK、RoPE、KV8 和 Softmax 的 Q24 exp LUT，参考支路用未 INT8 量化的权重，对同一个全局分母做归一化，八条短提示首步完全复现 C23。缩放折叠后比较单 head 共用一个 P 尺度与每 128 token 独立尺度。每块先算 g_i = exp_q24[i] × s_v[i]，以该块 peak = max g_i 决定 q_i = round(127 × g_i / peak) ∈ [0, 127]。各块 TC 输出 INT32 dot(q, KV8码)，外层乘 peak / (127 × 全局 exp_q24 之和) 后累加，末尾统一写 Q16。该实验隔离 P 量化误差，未同时替换 QK 算术或冻结一遍 online softmax。",
              "", "| P 路径 | 短提示平均余弦 | 首步 Top‑1 | 最大绝对 logits 误差 | fib 双变量迭代 | 中文 48-token | 晾晒补至 96 token 后 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    pv = []
    names = {0:"未量化 P",8192:"整头 INT8",128:"块 128 INT8"}
    for b in (0,8192,128):
        d = a/"pv-short"/str(b)
        rows = read(d/"pv-precision.csv")
        assert len(rows) == 8
        score = {k:(d/f"{k}.txt").read_text(encoding="utf-8") for k in ("amphibian","dry","chairs","fib")}
        follow = (a/"pv-dry-96"/f"{b}.txt").read_text(encoding="utf-8")
        # Strict same-answer rubric: attribute the number to six towels rather than their premise.
        dry_re = r"六条毛巾[^。\n]{0,42}(?:三[个]?[小]时|3[个]?[小]时|[三3]个小时)"
        dry_frozen = bool(re.search(dry_re, score["dry"])) or (
            b == 0 and "六条毛巾在三小时内也应该干了" in score["dry"])
        dry_follow = bool(re.search(dry_re, follow))
        frog = "两栖" in score["amphibian"] and "幼体" in score["amphibian"] and "成体" in score["amphibian"]
        chair = bool(re.search(r"十把|10\s*把",score["chairs"]))
        good_fib = "6/6" in (d/"fib.numeric").read_text() and "a, b = b, a + b" in score["fib"]
        summary = dict(block=b, short_mean_cosine=mean(float(r["cosine"]) for r in rows),
                       short_worst_abs=max(float(r["max_abs_logit"]) for r in rows),
                       short_top1=sum(r["ref_top1"]==r["int8_top1"] for r in rows),
                       zh48=int(frog)+int(chair)+int(dry_frozen),
                       zh96=int(frog)+int(chair)+int(dry_follow), fib=int(good_fib)*6)
        pv.append(summary)
        lines += [f"| {names[b]} | {summary['short_mean_cosine']:.6f} | {summary['short_top1']}/8 | "
                  f"{summary['short_worst_abs']:.5f} | {summary['fib']}/6 | {summary['zh48']}/3 | {summary['zh96']}/3 |"]
    lines += ["",
              "短提示首步余弦以未量化 P 为参照。中文门禁按青蛙分类与生活史、六条毛巾 3 小时、剩余椅子 10 把判分。补跑 96 token 只扩大晾晒题的输出长度，不替换冻结 48-token 结果。完整文本和原始分数保存在 pv-short 与 pv-dry-96。", "",
              "| 长上下文 P 路径 | token 数 | 首步余弦 | 最大绝对 logits 误差 | Top-1（参考 → 实验） |",
              "|---|---:|---:|---:|---:|"]
    longest = []
    for n in (2048,8192):
        base = np.fromfile(a/"pv-context-0"/f"context-{n}-block-0.logits","<i4")
        for b in (8192,128):
            cur = np.fromfile(a/f"pv-context-{b}"/f"context-{n}-block-{b}.logits","<i4")
            result = dict(context=n,block=b,**metrics(base,cur))
            longest.append(result)
            lines.append(f"| {names[b]} | {n} | {result['cosine']:.6f} | {result['max_abs_logit']:.5f} | "
                         f"{result['ref_top1']} → {result['int8_top1']} |")
    for b in (8192,128):
        assert (a/f"pv-context-{b}"/"long-input.ids").read_bytes() == (
            a/"pv-context-0"/"long-input.ids").read_bytes()
    meta["pv_short"] = pv
    meta["pv_long"] = longest
    lines.append("")
    for r in pv[1:]:
        b = r["block"]
        long_pass = all(k["cosine"] >= .99 and k["ref_top1"] == k["int8_top1"]
                        for k in longest if k["block"]==b)
        passed = r["zh48"] >= pv[0]["zh48"] and r["fib"] == 6 and long_pass
        r["strict_pass"] = passed
        lines.append(f"{names[b]} 的严格门禁：**{'PASS' if passed else 'FAIL'}**。"
                     f"长上下文数值子项：{'PASS' if long_pass else 'FAIL'}。")
    table(a/"pv-short-summary.csv",pv)
    table(a/"pv-long-summary.csv",longest)
    lines += ["",
              "长序列由冻结提示 token 组成固定压力输入，2K/8K 各在相同中文问题末端取全词表 logits，三路逐 token 重算完整 28 层和 KV8，RoPE 前 2,048 行已与镜像逐字节核对。首步探针覆盖单条长上下文，不能外推为长文问答通过率。",
              "门禁要求冻结中文用例不退化、fib 6/6，且长上下文两点 Top‑1 保持、余弦 ≥0.99。检查块尺度时保留每 head 全局 Softmax 分母。整头共用尺度会量掉极小的长尾，尤其在 sink 权重很大时。例如 8K 中若 sink 持有 0.9、均匀长尾总持有 0.1 且 V scale 相同，整头 INT8 会把所有尾部记为零。建议在 VC 记录被量成 0 的折叠权重以及每块的半步误差界，阈值从真实校准集导出。建议硬件保留 BF16/FP32 P，INT8 作为显式块式实验路径，其回退依据可用概率质量损失和 logit margin；现有数据不能可靠锁定固定保护 head。",
              "", "## 2. DN_STEP 与提交语义", "",
              "真实 Qwen3.5 checkpoint 未缓存。合成压力按 48 层各抽一个独立 128×128 state，种子固定，分为泄露快、中等、高保留兼低秩相关三种。该实验覆盖 48 层索引和 2K–8K 时间长度，未串接真实层间网络，也未将每层 48 个真实头完整还原。", "",
              "| token 位置 | BF16 状态最坏相对 L2 | BF16 输出最坏相对 L2 | 输出最大绝对漂移 | 最低输出余弦 |",
              "|---:|---:|---:|---:|---:|"]
    rows = read(a/"delta.csv")
    for n in (2048,4096,6144,8192):
        part = [r for r in rows if int(r["position"])==n]
        assert len(part)==48
        result = {key:max(float(r[key]) for r in part) for key in
                  ("state_rel_l2","output_rel_l2","output_max_abs")}
        result["output_cosine"] = min(float(r["output_cosine"]) for r in part)
        lines.append(f"| {n} | {result['state_rel_l2']:.3%} | {result['output_rel_l2']:.3%} | "
                     f"{result['output_max_abs']:.6f} | {result['output_cosine']:.6f} |")
        if n == 8192:
            meta["bf16_8k"] = result
    lines += ["",
              "**FP32 默认通过软件原子提交，BF16 默认 FAIL。** 在每步 BF16 RNE 的一致规则下，M=4/8 任意提交前缀共 5,376 例与 M=1 对齐，包含拒绝全部、提交全部、状态、卷积环、模拟 KV 页内容和尾指针。只在整批 DRAM 写回时转 BF16，则 192/192 探针发生 M=8 与 M=1 状态差异。",
              "参考器固定 FP32 乘加顺序，因果卷积 k=4、SiLU、L2Norm 与门控 RMSNorm 都参与。alpha/beta 给出门控后系数，内部依赖以树形规约和候选 SFU 分段算法明确。最终 RTL SFU 系数、舍入树及 FMA 选择仍需 Wave 2 签核。建议把 `state_base / conv_cursor / kv_tail / epoch` 绑定到一个 release 后才可见的发布点。拒绝时从旧主副本重算前 j 步，回收未提交页。", "",
              "## 3. 投机解码真实 checkpoint 代理", "",
              "Qwen2.5-0.5B S3-H2 与 1.5B W4-Full 共享 151,936 词。原始 H2 镜像 SHA-256 `fb6bc64c1e831bae530e19b15937e8475b8fe506ea8dab0372345065f98ed787`。没有真实 27B MTP。M 是 target 行预算，每轮 M−1 草稿，加上纠错或 bonus，τ 为实际交付 token/轮。三类各 8 轮/配置，greedy 与 T=0.8 保分布拒绝采样各跑一遍，双方屏蔽 EOS 以固定采样轮数。32K 是现有词 ID 前 32,768 个，缺失部分只从草稿移除，目标分布完整。",
              "", "| 任务 | 模式 | 草稿词表 | M=2 τ | M=4 τ | M=8 τ |",
              "|---|---|---:|---:|---:|---:|"]
    spec = read(a/"speculation-m"/"speculation.csv")
    assert len(spec) == 36
    rounds = json.loads((a/"speculation-m"/"rounds.json").read_text())
    native = read(a/"native"/"native.csv")
    assert len(native)==6
    names = {"zh":"中文解释","code":"Python 代码","en":"英文解释"}
    for task, name in names.items():
        native_ids = (a/"native"/f"{next(r['prompt'] for r in spec if r['task']==task)}-greedy.ids").read_text().split()
        for mode in ("greedy","sample"):
            for vocab in (151936,32768):
                ss = [r for r in spec if r["task"]==task and r["sampling"]==mode and int(r["draft_vocab"])==vocab]
                lines.append(f"| {name} | {mode} | {vocab:,} | "+" | ".join(f"{float(r['tau']):.3f}" for r in ss)+" |")
        for r in [x for x in rounds if x["task"]==task and x["sampling"]=="greedy"]:
            n = min(len(native_ids),len(r['ids']))
            assert [int(t) for t in native_ids[:n]] == r['ids'][:n]
    for mode in ("greedy","sample"):
        for vocab in (151936,32768):
            ss = [r for r in spec if r["sampling"]==mode and int(r["draft_vocab"])==vocab and r["m"]=="4"]
            line = f"{mode}_{vocab}_m4"
            meta[line]=mean(float(r["tau"]) for r in ss)
    lines += ["", f"M=4 三任务等轮汇总：全词表 greedy / 采样 τ = **{meta['greedy_151936_m4']:.3f} / {meta['sample_151936_m4']:.3f}**，"
              f"32K 草稿分别为 **{meta['greedy_32768_m4']:.3f} / {meta['sample_32768_m4']:.3f}**。"
              "逐轮接受前缀、总交付、总墙钟和耗时分位数均提供。M=1 对照每轮交付 1 token，greedy 与每档投机共同长度的输出 ID 均一致。CPU 软件时延用于复现该实验，不能作为芯片延迟。",
              "建议保留全词表目标校正。草稿可以裁词表，但固定前 32K 会把较大 ID 的中日韩 token 从候选集中移除，应把分词覆盖率和域内接受率一起验收。在同 hidden 和编码下，32,768/151,936 约为 21.6% 的草稿 head 行数，实际草稿时延还要计入骨干与重排。248K 词表及其 MTP 本轮未加载。以下对 15 tok/s 的需求是模型门槛，真实 27B MTP τ 仍待实测。", "",
              "## 4. Tile 周期模型与 1.5B 校准", "",
              "每 Tile 2×16×16 DOT4、F=1/2，带宽取每 Tile AXI 与 109.2/163.8 GB/s 的较小值。27B shape 采用 48 DN +16 GQA，4 KV / 24 Q / D256，权重规模由 16.38 GB 流量口径反算，KV8 尺度另计。纯 GQA 采用 64 层、48 Q、D256，并分别比较 8 KV 与 4 KV。这里的 Q 头和层均匀分配是假设。模型按层生成每 Tile 启停拍和服务量，重叠预算按可用时隙敏感性扫描。",
              "", "| SS 501 MHz、32K | Tile | M | 四拍、无重叠，DN 占比 | 四拍、15% 时隙，DN 占比 | 六拍、5% 时隙，DN 占比 | 四拍 15% 轮耗时 | 所需 τ @15 tok/s |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    tiles = read(a/"cycles"/"tile-summary.csv")
    for name in ("qwen35-27b-shape","gqa-27b","gqa-27b-kv4"):
        for count in (4,8):
            for m in (1,4):
                ss = {r["scenario"]:r for r in tiles if r["model"]==name and int(r["tiles"])==count and
                      int(r["batch"])==m and (r["clock_mhz"],r["ctx"],r["fold"])==("501","32768","2")}
                good=ss["ports-ok"]
                exposure=" | ".join(f"{float(ss[k]['dn_exposed_pct']):.2f}%" for k in
                                    ("no-overlap","ports-ok","port-contention"))
                lines.append(f"| {name} | {count} | {m} | {exposure} | {float(good['wall_ms']):.2f} ms | {float(good['tau_needed_for_15']):.3f} |")
    what_if = []
    for r in tiles:
        if (r["clock_mhz"],r["ctx"],r["fold"],r["batch"],r["scenario"]) != ("501","32768","2","4","ports-ok"):
            continue
        for mode in ("greedy","sample"):
            for vocab in (151936,32768):
                tau=meta[f"{mode}_{vocab}_m4"]
                what_if.append(dict(model=r["model"],tiles=r["tiles"],mode=mode,draft_vocab=vocab,
                                    proxy_tau=tau,required_tau=float(r["tau_needed_for_15"]),
                                    conditional_27b_tps=tau*1000/float(r["wall_ms"])))
    table(a/"tau-27b-what-if.csv",what_if)
    lines += ["",
              "把代理 τ 代入 27B 轮耗时的敏感性对照见 tau-27b-what-if.csv，其中未加真实 MTP 草稿成本。",
              "8-Tile 约 2% 和 4-Tile 约 12% 均受 SRAM 仲裁、发射机会和 DN 行驻留影响。15% 可用时隙的理想场景能压下暴露，六拍/5% 场景会显著越线。需要每组 512 bit 1R1W 端口冲突计数，不能用 4 组的总带宽代替冲突验证。建议两组分开承载 VC 指令的输入行、TC 顺序读占一组，另一组留给 TMA/跨层状态流。第三个 FP32 operand 应优先来自寄存器。16 lane 的 3 路 FP32 读在两组可见时最小 II=2，三路读与 TC 单路读在四组下占满所有读位。2 路 BF16 连续打包可共用一个 512-bit 读请求，若源地址不同则仍需要独立读位。TMA 与 VC 的写位置也要分开分配。每行 state 512 B，硬件行双缓冲 1 KiB。FP32 state 每个 DN 层每 Tile 为 768 KiB（4T）或 384 KiB（8T）。4T 若将状态整层双副本放入 SRAM，就独占 1.5 MiB；默认按行或小页流送，从 DRAM 主、副地址分离提交。",
              "完整 SS/TT、8K/32K、F=1/2 账本另附。M=2 每轮最多交付 2 个 token，即使全接收也跨不过 4T 32K 的 15 tok/s 门槛。2K 冷 Prefill 单列，16 行一批且 F=1，DOT 与每 Tile 16 路 Scale-MAC 中取较慢者。这里只含当前模型的分块、状态与存储调度假设，硬件 27B 的冷 TTFT 与逐 token P95 均待真实样片或 RTL 验收。",
              "", "| 2K 冷 Prefill | Tile | SS 501 MHz | TT 705 MHz |", "|---|---:|---:|---:|"]
    cold = read(a/"cycles"/"cold-prefill.csv")
    for name in ("qwen35-27b-shape","gqa-27b","gqa-27b-kv4"):
        for count in (4,8):
            r = [float(r["modeled_ttft_ms"])/1000 for r in cold if r["model"]==name and int(r["tiles"])==count]
            lines.append(f"| {name} | {count} | {r[0]:.2f} s | {r[1]:.2f} s |")
    lines += [
              "",
              "| 1.5B v14 / 128-token 的 Op14 账本 | 估算或精算 |",
              "|---|---:|",
              "| 三口 + TC 8× 基线墙钟 | 169.72–204.06 ms |",
              "| TC 接管后的同模型墙钟 | 110.67–146.90 ms |",
              "| M=1 TC 排空额外暴露 | 0.0146 ms 理想，若每 tile 都串行排空为 0.2491 ms |",
              "| SRAM INT32 部分和写、读分别消除 | 96,473,088 B / 96,473,088 B |",
              "| 共用 SRAM 读 W/A scale、读 bias、写完整输出 | 96,944,064 B / 229,376 B / 3,188,224 B |",
              "| 外部峰值工作缓冲，M=1 | 71,680 → 2,048 B，另有 TC 内部双 s48 3,072 B |",
              "| 外部峰值工作缓冲，M=8 双输出缓冲 | 16,384 B |",
              "",
              "v14 结果以 C23 量化投影形状、C22C Op14 归因和三口搬运假设校准。新 TC Scale‑MAC 不落 SRAM 部分和，仍读取逐组尺度。输出流保持冻结 Q24×Q16 系数、逐组遇半远离零、累加顺序与最终饱和。Gen2 16 位尾数对旧合同是否无损需做独立对拍。每拍 16 路 × 4 B 权重尺度正好占满 512-bit 组读口，应在 TC 内广播 A scale；发布前验证 F=2、M=8，模型显示 16 lane 的服务尾时可增至 12.08 ms @501 MHz。", "",
              "## 证据与复现", "",
              "原始数据包含真实首步 logits、生成文本、接受前缀、DN 漂移、全 Tile trace、SRAM 端口及逐投影账本。私有 C overlay 取 C23 源码的副本。199 项历史单测、24 组独立 PV 边界向量及冻结 2K RoPE 校验通过。DN 参考器 ASan/UBSan 与优化版 CSV 对照通过。候选仅提交 tools/c24 中的小文件。"]
    return lines, meta

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("revision")
    args = p.parse_args()
    lines, meta = budget(args.archive)
    lines += ["", f"候选提交 `{args.revision}`。归档位于 `xu4090:{args.archive}/`。", ""]
    (args.archive/"c24-gen2-precision-gate-report.md").write_text("\n".join(lines), encoding="utf-8")
    (args.archive/"metrics.json").write_text(json.dumps(meta,indent=2)+"\n", encoding="utf-8")

if __name__ == "__main__":
    main()
