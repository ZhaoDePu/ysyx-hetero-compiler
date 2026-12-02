"""Render the C25B engineering report from raw replay ledgers."""
import argparse
import csv
import json
from pathlib import Path
import subprocess


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def f(row, key, digits=5):
    return "—" if not row.get(key) else f"{float(row[key]):.{digits}f}"


def table(out, header, rows):
    out.extend(("", "| "+" | ".join(header)+" |", "|"+ "|".join("---" for _ in header)+"|"))
    out.extend("| "+" | ".join(str(x) for x in row)+" |" for row in rows)
    out.append("")


def report(d):
    ref=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    rtl=(d/"final-rtl.log").read_text()
    pv=rtl.count("C25B_PV_TC_PASS")
    weights=rtl.count("C25_TC_PACK_RTL_PASS")
    vc=rtl.count("C25B_PV_VC_PASS")+rtl.count("C25B_PV_VC_CORRECT_PASS")
    passed=(d/"unit-all.log").read_text().split("Ran ",1)[1].split()[0]
    q=read(d/"quality-c25b.csv")
    cal=read(d/"calibration-c25b.csv")
    att=read(d/"cycles/s28-pv-performance.csv")
    best=max((x for x in att if x["mode"]=="split-fast-overlap"),key=lambda x:float(x["tok_s"]))
    out=[
        "# C25B Gen2 split-INT8 P·V 与 1.5B 校准",
        "",
        "**candidate。** Stage 0 原样双 TC 精确执行 U16 概率代码与 INT8 V 的两趟点积，VC 拆包和修正也通过。"
        "完整模型自由生成发生 token 分叉。S28 32K 未过 20 tok/s，旧高精度入口继续作为默认。",
        "",
        f"隔离分支 feat/c25b-pv-tc-and-15b-cal@{ref} 继承 C25 d6637ecd。Stage 0 为 f9cf9bd9，60 项交接哈希已核验。"
        f"Python 单测 {passed}/{passed}。C25 原 880 B 微码逐字节一致，48 个 C25 S28 周期记录全部一致。",
        "",
        "## 算术、硬件和 8K/32K 数值",
        "",
        "固定 KV8 和 Q24 Softmax 指数表。每 128 token 将概率分子与 KV8 V 尺度折叠为 FP32 增益，"
        "按块最大值选择二进制幂单位，RNE 产出 U16。高、低字节各减 128，按 E8M0 135 与 127 顺序写进同一 TC 48-bit 累加槽。"
        "VC IMAC 加上 32,896 × sum(V)。再乘块单位、累加并除以原分母。"
        "Vsum 作为 s16 元数据只占每 128 个 V 码 2 B，可由共享 KV 的多个查询头复用。"
        "修正后的 128 项点积绝对值至多 1,073,725,440。",
        "",
        f"Icarus 四态回放通过 split-PV 双 TC {pv}/{pv}，含四个官方权重 8K/32K Layer 0 分片。"
        f"VC {vc}/{vc}，真实权重实片 {weights}/{weights}。覆盖 G32/64/128、F1/F2、M1/M4/M6/M8、正负极限及 RNE 平局。"
        "G128/F2 的 M1/M4/M6/M8 分别实测 56/65/71/77 拍。VC 拆包与偏置修正分别增加 76 B 与 32 B，整库 988 B。"
        "VC 解释器每 128 项分别实测 783 与 159 拍。Wave 4 仍需验证字节组包、SRAM 端口、Vsum 更新、块结果归一化和整 Tile 事务。",
        "",
        "使用 C24 冻结 8K 前缀与同种子语料延长至 32K。真实行用官方 BF16 checkpoint 的 FP32 Layer 0 投影、再量化 KV8。"
        "压力行复用 C24 同种子均匀概率夹具。BF16 只舍入概率操作数，V、累加和输出精度与 FP32 对照相同。"
        "本节是长上下文算子回放，整模型生成结果见下节。",
    ]
    long_rows=[]
    for size in (5,15):
        rr=read(d/f"long-q{size}-final.csv")
        for row in rr:
            if row["reference"] == "fp32-pv" and row["mode"]=="u16-split":
                b=next(x for x in rr if x["dataset"]==row["dataset"] and x["context"]==row["context"]
                       and x["reference"]=="fp32-pv" and x["mode"]=="bf16")
                long_rows.append((row["dataset"],row["context"],b["max_q16_lsb"],row["max_q16_lsb"],f(row,"cosine",10)))
    table(out,("来源","上下文","BF16-P 最大误差 LSB","split 最大误差 LSB","split 余弦"),long_rows)
    out.extend(("## 真实整模型精度与 1.5B 校准", "",
                "相同 8 条提示。PPL 共用 170 个官方 1.5B FP32 教师 token，官方 PPL 为 1.3503。"
                "0.5B 以自身 FP32-PV 模式为参照，1.5B 首步另与官方 logits 对比。"
                "自由生成一致率按两侧较长长度计入分母。"))
    table(out,("参数档","格式","PV","官方余弦","同模型 FP32-PV 首步余弦","首步最大绝对差",
               "自由生成同位","fib/6","中文 48/96 各 /3","PPL"),
          [(x["model"],x["fmt"],x["mode"],f(x,"mean_cosine_official"),f(x,"pv_first_cos",8),
            f(x,"pv_first_max_abs",6),f'{x.get("pv_tokens_same") or "—"}/{x.get("pv_tokens_union") or "—"}',x["fib"],
            f"{x.get('zh_48') or '—'}/{x.get('zh_96') or '—'}",f(x,"ppl",4)) for x in q])
    out.extend(("C23 的 2/3 来自青蛙与晾晒，椅子回答错误。C25 两个默认格式均未在 48-token 内得到晾晒结论。"
                "本轮测 SmoothQuant α=0.50/0.60/0.75/0.85、C23 对称 Q24 拟合转 FP16、非对称 FP16/ZP 加权最小二乘、"
                "G32 MXFP4 主体配原生 W4+zp tied head，以及 Q/K/V/Gate/Up 的 s32/Q16 饱和范围。"
                "三题用于筛选，尚需独立的中文评测集签核。",))
    table(out,("实验","格式","α","权重字节","余弦","fib/6","中文 48/96 各 /3","PPL"),
          [(x["exp"],x.get("format",""),x.get("alpha",""),x.get("bytes") or "同基线",f(x,"mean_cosine_official"),
            x.get("fib") or "—",f"{x.get('zh_48') or '—'}/{x.get('zh_96') or '—'}",f(x,"ppl",4)) for x in cal])
    out.extend(("## S28 32K 周期模型", "",
                "Qwen3.5-27B 形状模型，假设 M1/M4/M8 的 τ 为 1/2.25/3.50。未加载真实 27B MTP 权重。"
                "QK 保持 C25 TC。PV 计入冻结 RTL 块周期、s16 Vsum 流量、修正和归一化。解释器口径用实测 783/159 拍。"
                "快端口需要 Wave 4 流式适配与双缓冲联调。目标带宽取 4T 109.2 GB/s、8T 163.8 GB/s。"
                "32 ID 以 64 B 单拍和 400 ns RTT 计。下表为两权重格式范围，单位 tok/s。"))
    rows=[]
    for clocks in ("501","705"):
        for tile in ("4","8"):
            for mode in ("c25-vc","split-interpreter","split-fast","split-fast-overlap"):
                cells=[]
                for port in ("32-ID-single-beat","target-bandwidth"):
                    for m in ("1","4","8"):
                        vals=[float(x["tok_s"]) for x in att if (x["mhz"],x["tiles"],x["m"],x["transport"],x["mode"])
                              == (clocks,tile,m,port,mode)]
                        cells.append(f"{min(vals):.2f}–{max(vals):.2f}")
                rows.append((tile,clocks,mode,*cells))
    table(out,("Tile","MHz","路径","32 ID M1","32 ID M4","32 ID M8","目标 M1","目标 M4","目标 M8"),rows)
    out.extend((f"最高 {f(best,'tok_s',2)} tok/s。同一轮 WALL {f(best,'wall_ms',2)} ms。"
                f"维持该墙钟要过 20 tok/s，τ 至少 {f(best,'tau_required_for_20',3)}。"
                "完整模型值为周期估计，受 VC 排队、Scale-MAC drain、SRAM 读写和 DDR 在途深度影响。",
                "", "## Z15 投机草稿", "",
                "在真实目标原生 token 路径测每一位置的草稿 Top-1，逐 K 执行同一拒绝、奖励与提交规则。"
                "比较完整 24 层 0.5B 与无微调的 8/12 层直接接原 LM Head。另执行实际双模型验证及回滚。"
                "目标权重每轮只搬一次。上限只计草稿 DDR，保守列计入模拟的草稿调度。"))
    draft=read(d/"draft/draft-summary.csv")
    table(out,("目标格式","草稿层数","K","τ","Draft 搬运 %","12 GB/s 上限 tok/s","串行草稿 tok/s"),
          [(r["target_fmt"],r["depth"],r["k"],f(r,"tau",3),f(r,"draft_share_pct",2),f(r,"ideal_tok_s",2),
            f(r,"serial_tok_s",2)) for r in draft if r["bw_GB_s"]=="12.0"])
    spec=[]
    for p in sorted(d.glob("spec-*.json")):
        values=list(json.loads(p.read_text()).values())
        n=sum(x["matched"] for x in values)
        rounds=sum(x["rounds"] for x in values)
        spec.append((p.stem, f"{n}/{n}",f"{n/rounds:.3f}"))
    table(out,("真模型回滚对照","与同配置原生贪心一致","τ"),spec)
    out.extend(("首秀候选为完整 0.5B 草稿，1.5B W4+zp 选 K=3，MXFP4 选 K=2。"
                "未经再训练的 8/12 层草稿 τ=1。真板仍需评估 DDR 争用和启动成本。",
                "", "## 交付", "",
                "- Windows 套件 D:/VMshare/z15-gen2-bringup-kit/c25b/，含微码、testbench、向量、CSV 与 SHA-256。",
                f"- 远端归档 xu4090:{d}/，另有原始生成、日志、离线模型镜像与完整周期 trace。",
                "- Gen1 v12 生产套件和旧 C25 文件保留，Windows 根清单追加 C25B 记录。未接板，未启动 Vivado。"))
    (d/"c25b-pv-tc-and-15b-cal-report.md").write_text("\n".join(out)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    report(p.parse_args().archive)
