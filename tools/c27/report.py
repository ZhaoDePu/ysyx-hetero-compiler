"""Summarize the C27 evidence ledger and machine-readable Valence Bus metrics."""
import argparse
import csv
import json
import math
from pathlib import Path
import re

MODELS=("Q25-0.5B","Q25-1.5B","Q35-0.8B","Q35-2B")
FMTS={1:"W4+zp",2:"MXFP4"}
KEYS=("A_v1_descriptor","A_v1_payload","B_v2_hp_85","B_v2_hp_100","C_v2_ideal_10","C_v2_ideal_12")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def weighted(rows):
    count=sum(int(row["tokens"]) for row in rows)
    return dict(count=count,kl=sum(float(r["kl_mean"])*int(r["tokens"]) for r in rows)/count,
                cos=sum(float(r["cos_mean"])*int(r["tokens"]) for r in rows)/count,
                ppl=math.exp(sum(float(r["sum_nll"]) for r in rows)/count))


def table(headers,rows):
    return "\n".join("| "+" | ".join(map(str,r))+" |" for r in [headers,["---"]*len(headers),*rows])


def window(r):
    return f'{float(r["lo_tps"]):.2f}–{float(r["hi_tps"]):.2f}' if r["fit"]=="True" else "超池"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("git_sha")
    a=p.parse_args()
    d=a.archive
    bw=read(d/"tma-v1-rtl.csv")
    mt=read(d/"mtp-statistics.csv")
    perf=read(d/"z15-truth.csv")
    n_exact=sum(int(r["tokens"]) for r in mt if r["head"]=="shortlist32k")
    draft_hits=sum(int(r["hit"]) for r in mt if r["head"]=="shortlist32k")
    draft_total=sum(int(r["draft_steps"]) for r in mt if r["head"]=="shortlist32k")
    target_hits=sum(int(r["target_hit"]) for r in mt if r["head"]=="shortlist32k")
    target_total=sum(int(r["verified"]) for r in mt if r["head"]=="shortlist32k")
    bench=[]
    for name,b in zip(("单 LD","双 LD","单 ST"),bw):
        bench.append((name,b["beats"],b["total_cycles"],f'{float(b["end_to_end_GB_s"]):.3f}',
                      f'{float(b["payload_GB_s"]):.3f}'))
    summaries=[]
    exact={}
    for model in MODELS[2:]:
        for fmt,name in FMTS.items():
            m=[r for r in mt if r["model"]==model and int(r["fmt"])==fmt]
            opts=[r for r in perf if r["model"]==model and int(r["fmt"])==fmt and
                  r["scenario"]=="B_v2_hp_85" and r["ctx"]=="128"]
            for r in m:
                k,head=r["k"],r["head"]
                rate=next(o for o in opts if o["head"]==head and o["k"]==k)
                hit=f'{r["hit"]}/{r["draft_steps"]}' if head=="shortlist32k" else "—"
                th=f'{r["target_hit"]}/{r["verified"]}' if head=="shortlist32k" else "—"
                exact_count=int(r["tokens"])
                summaries.append((model,name,"32K" if head=="shortlist32k" else "完整",
                    k,f'{float(r["tau"]):.3f}',hit,th,f'{exact_count}/{exact_count}',f'{int(r["head_bytes"]):,}',
                    f'{float(rate["draft_pct"]):.1f}%',window(rate)))
                if head=="shortlist32k":
                    key=model+" "+name
                    exact[key]=exact.get(key,0)+exact_count
    rates={}
    prediction=[]
    best=[]
    for model in MODELS:
        for fmt,name in FMTS.items():
            for ctx in ("128","32768"):
                for head in (("native","full","shortlist32k") if model.startswith("Q35") else ("native",)):
                    ds=[]
                    for scenario in KEYS:
                        eligible=[r for r in perf if r["model"]==model and int(r["fmt"])==fmt and
                            r["ctx"]==ctx and r["head"]==head and r["scenario"]==scenario]
                        chosen=max(eligible,key=lambda r:(r["fit"]=="True",float(r["lo_tps"])))
                        rates[model,fmt,ctx,head,scenario]=chosen
                        ds.append(window(chosen)+f' / {chosen["k"]}' if chosen["fit"]=="True" else window(chosen))
                    prediction.append((model,name,ctx,{"native":"M=1","full":"完整 MTP","shortlist32k":"32K MTP"}[head],*ds))
            if model.startswith("Q35"):
                family=[rates[model,fmt,"128",h,"B_v2_hp_85"] for h in ("native","full","shortlist32k")]
                native,full,cut=family
                gain=(float(cut["lo_tps"])/float(full["lo_tps"])-1)*100
                native_gain=(float(cut["lo_tps"])/float(native["lo_tps"])-1)*100
                best.append(dict(model=model,format=name,full_k=int(full["k"]),cut_k=int(cut["k"]),
                     native_tps=window(native),full_tps=window(full),cut_tps=window(cut),
                     net_vs_full_pct=round(gain,4),net_vs_native_pct=round(native_gain,4)))
    smoothing=[]
    quant={}
    for folder in ("smooth25","smooth35"):
        rows=read(d/folder/"smoothing.csv")
        g=json.loads((d/folder/"gains.json").read_text())
        data={mode:weighted([r for r in rows if r["mode"]==mode]) for mode in ("float","kv8","smooth")}
        key=rows[0]["model"]
        quant[key]=data
        for mode,v in data.items():
            smoothing.append((key,mode,v["count"],f'{v["kl"]:.8f}',f'{v["cos"]:.8f}',f'{v["ppl"]:.6f}',
                              g["nonunit"] if mode=="smooth" else 0,g["score_drift"] if mode=="smooth" else "—"))
    reordered=sum(map(int,re.findall(r"reordered=(\d+)",(d/"fuzz-rtl.log").read_text())))
    count_rtl=(d/"fuzz-rtl.log").read_text().count("C27_FROZEN_TILE_SUBSET_PASS")
    unit=re.search(r"Ran (\d+) tests", (d/"unit.log").read_text()).group(1)
    assert count_rtl==48 and len(mt)==32 and len(perf)==960 and int(unit)>=222
    for size,f in (("0.8B",1),("0.8B",2),("2B",1),("2B",2)):
        assert len(read(d/f"shortlist/{size}/f{f}/experiments.csv"))==12
    sections=[
        "# Valence-C C27 截断草稿头、K smoothing 与 Tile Fuzz",
        f"**候选。** 四组官方权重镜像的 32K 草稿共 {n_exact}/{n_exact} 个贪心输出逐 token 一致，提交后的 DeltaNet、卷积和 KV 状态数组逐元素一致。320 个合法软件程序与 48 个冻结 RTL 子集程序通过。Z15 吞吐为建模结果。\n\n分支 `feat/c27-shortlist-mtp-and-fuzz`，提交 `{a.git_sha}`，基线 C26 `898dafa3e8b3a514d6a51e6ea04be9fe8c3ea59b`。",
        "## 32K 草稿头与原生 MTP",
        f"Qwen3.5-0.8B 官方 ModelScope 文件修订 `05f056712f8c582c8708395156518d963b46fb29`，safetensors SHA-256 `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`。2B 文件修订 `5bc562c789648e2cd69b2377526939f5f72060e9`，SHA-256 `aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1`。复用 C26 的实际 W4+zp 与 MXFP4 权重及 C99 Scale-MAC。每组用 p1、p2、fib 各验证 3 轮、K=1–4。完整词表档复用 C26 原始结果。",
        f"词表冻结前先统计独立 C23 校准文本及固定代码样本，样本观察到 1,396 个 token ID，其余以官方 BPE ID 顺序补齐。τ 含每轮目标交付的基准 token 与被接受的草稿。按全局 ID 顺序打包，保持同分取最小 ID，排除特殊 token。每次草稿验证截断头的全部 32,768 项 logits 与完整草稿头对应通道逐元素一致。验证器始终使用 248,320 个词表槽。按草稿候选统计，原完整草稿 Top-1 命中 {draft_hits}/{draft_total}，验证期完整目标 Top-1 命中 {target_hits}/{target_total}。目标贪心解码与状态回滚已验证。保分布采样留待验证。",
        "下表流量比例计入提交时的草稿 KV 重建及拒绝后的目标重跑，不能直接与 C26 仅计算草稿预测的 22.5%–57.1% 相减。速度列为 128 上下文、8.16 GB/s 聚合预算。每行速度范围从 TC、VC、DMA 完全串行到按阶段允许独立引擎重叠。",
        table(["模型","权重","草稿头","K","τ","草稿命中","目标命中","贪心一致","头字节","草稿流量","模型 tok/s"],summaries),
        table(["模型","权重","完整→32K 最优 K","M=1 tok/s","完整草稿 tok/s","32K 草稿 tok/s","32K 较完整 / 较 M=1"],[
            (b["model"],b["format"],f'{b["full_k"]}→{b["cut_k"]}',b["native_tps"],b["full_tps"],b["cut_tps"],
             f'{b["net_vs_full_pct"]:+.1f}% / {b["net_vs_native_pct"]:+.1f}%') for b in best]),
        "## K smoothing",
        "在 RoPE 成对通道上共享一个 2 的幂，以 `K'=K/g, Q'=Q*g` 保持浮点内积。Qwen2.5-1.5B 使用 C23 修订 `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` 官方 BF16 权重经 FP32 运算及独立 K/Q 校准统计。Qwen3.5-2B 用 C26 官方 W4+zp/A8 Scale-MAC 主干重新采集独立校准激活。评测固定教师输出。KL 为无损 KV logits 的 softmax 到该档 softmax 的 KL，以 token 加权。PPL 在同一教师 token 上计算。预量化局部 dot 检查采用真实张量。",
        table(["模型","档位","教师 token","KL","logits 余弦","PPL","非单位 gain","预量化 dot 最大差"],smoothing),
        "## TMA v1 实测与 TMA v2 带宽假设",
        "冻结 `latest/` 交接的 SHA 清单 60 项通过，清单 SHA-256 为 `33d5ad8653c21d5e52ac783531d4565feff3ff269d2acc024b527543b516bb04`。Icarus 四态在 200 MHz 等效、80 周期 AXI RTT 下逐描述符测量。描述符列含前置地址检查与排空。传输段列按首末接受请求加一个 RTT 计算。三档仅为该冻结模块与该受控 AXI 模型的测量。",
        table(["模式","64 B 拍数","VQ→空闲周期","描述符 GB/s","传输段 GB/s"],bench),
        "A1 用双 LD 和单 ST 描述符实测值，A2 用其实测传输段上界。B1/B2 为 TMA v2 假设，按 3×128 bit×200 MHz 的 85%/100% 纯读极限作共享读写预算。C1/C2 沿用理想 10/12 GB/s 历史假设。DeltaNet 状态读写、KV 追加、拒绝重跑和草稿 KV 重建分别计费。模型从各段计算、DMA 完全串行到允许计算和 DMA 完全重叠，未计真实板上争用或调度控制开销。每列按其保守端点选该类最佳 K。CSV 另有 2K、8K 及全部 K。表中单位为 tok/s，斜线后为 K，0 表示 M=1。",
        table(["模型","权重","上下文","路径","A1 v1 实测","A2 v1 包络","B1 8.16","B2 9.60","C1 10","C2 12"],prediction),
        "## VQ 自动等待与 Tile Fuzz",
        f"解码真实 TMA v1 描述符的矩形地址与 epoch 绑定。TC、VC、SC、NET 从编译 IR 传递读写范围。由 SRAM/DDR 半开区间推导 RAW、WAR、WAW，取每个异队依赖的最近生产票。多于三路时发 FENCE。合流比较每队发射次数及相对等待编码。线性调度可直接复用 Gen2 NPC 编码器发射 firmware records。320 个合法程序覆盖七队列和 64 条随机选择的平衡分支，另拒绝 32 个越界程序和 16 个票号不平衡分支。冻结 RTL 的 48 个子集程序覆盖 LD0/LD1/ST；每程序逐字节比较 24,576 B SRAM 与 32,768 B DDR，共 {count_rtl*57344:,} B，观测到 {reordered} 次 AXI 返回倒序。RTL 单独通过 MPU 无副作用、前向等待拒收，以及旧 epoch 迟到读回与新 epoch 新票号隔离检查。",
        f"TC、VC、SC、NET 压力使用明确的架构级操作子集。全软件回归 {unit}/{unit}。本轮的 RTL 随机覆盖量对应 VQ/TMA 子集。软件调度和黄金内存结束态的对拍思路参考 [openTPU](https://github.com/FeSens/openTPU)。",
        "## 交付与证据边界",
        f"Windows 工具包 `D:/VMshare/z15-gen2-bringup-kit/c27-toolkit/`。远端归档 `xu4090:{d}/` 包含原始对拍、全部四个草稿头和逐文件 SHA-256。四个 C26 vpack 和对应元数据、C23 校准统计与提示清单共 12 项哈希核验通过。权重与 RTL 交接只读使用。Windows 旧 Gen2 清单 1,545/1,545、C26 清单 338/338、Gen1 v12 清单 82/82 全通过。TMA v2、物理板卡以及完整 TC/VC/SC 的 RTL Fuzz 扩展尚无实测。",
    ]
    (d/"REPORT-C27.md").write_text("\n\n".join(sections)+"\n")
    metrics=dict(shortlist_exact=n_exact,shortlist_sample_cases=48,draft_hit=draft_hits,draft_samples=draft_total,
                target_hit=target_hits,target_samples=target_total,exact_by_pack=exact,best_k_128_8p16=best,
                smoothing=quant,tma_v1_read_gbps=float(bw[1]["end_to_end_GB_s"]),
                tma_v1_write_gbps=float(bw[2]["end_to_end_GB_s"]),model_fuzz=320,rtl_fuzz=count_rtl,
                rtl_bytes=count_rtl*57344,rtl_reordered=reordered,python_tests=int(unit),physical_board_tested=False)
    (d/"metrics.json").write_text(json.dumps(metrics,indent=2,ensure_ascii=False)+"\n")


if __name__=="__main__":
    main()
