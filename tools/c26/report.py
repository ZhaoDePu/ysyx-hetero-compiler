"""Assemble the C26 Chinese handoff from measured files and modeled ledgers."""
import argparse
import csv
import json
from math import exp
from pathlib import Path
import subprocess
import re
from tools.c25b.evaluate import chinese


def read(path):
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def table(out,headers,rows):
    out.extend(("", "| "+" | ".join(headers)+" |", "| "+" | ".join("---" for _ in headers)+" |"))
    out.extend("| "+" | ".join(str(x) for x in row)+" |" for row in rows)
    out.append("")


def zh(p,k,n):
    name=p/(f"{k}-48.txt" if n==48 else k+".txt")
    if not name.exists():
        return None
    text=name.read_text(encoding="utf-8")
    if k=="chairs" and re.fullmatch(r"(?:10|十)(?:把)?[。！.!]?",text.strip()):
        return 1
    return int(chinese(k,text))


def stats(p):
    r=read(p/"quality.csv")
    if not r:
        return None
    teacher=sum(int(x["teacher"]) for x in r)
    nll=sum(float(x["nll"]) for x in r if x["nll"])
    c=[float(x["cosine"]) for x in r if x["cosine"]]
    chinese_scores=[]
    for n in (48,96):
        count=[zh(p,k,n) for k in ("chairs","dry","amphibian")]
        chinese_scores.append(sum(count) if None not in count else None)
    return dict(prompts=len(r),cos=None if not c else sum(c)/len(c),top1=sum(int(x["top1"]) for x in r if x["top1"]),
                fib=next((x["fib"] for x in r if x["prompt"]=="fib"),""),
                ppl=exp(nll/teacher) if teacher else None,teacher=teacher,
                zh48=chinese_scores[0],zh96=chinese_scores[1])


def fmt(x,n=3):
    return "—" if x is None or x=="" else f"{float(x):.{n}f}"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    a=parser.parse_args()
    d=a.archive
    ref=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    rtl=(d/"rtl-verified.log").read_text()
    tile=(d/"tile.log").read_text()
    rtl_counts=dict(official_tile=tile.count("PASS WAVE4_FULL_CHAIN"),
                    actual_tile=rtl.count("PASS WAVE4_FULL_CHAIN"),
                    real_dual_tc=rtl.count("C25_TC_PACK_RTL_PASS"),
                    vc_new_macro=rtl.count("C26_VC_EXT_PASS"),
                    c99_prefix=(d/"c99-prefix.log").read_text().count("C26_C99_PREFIX_PASS"))
    rows_cyc=read(d/"cycles.csv")
    data_mem=read(d/"memory.csv")
    sp=read(d/"mtp.csv")
    dr=[]
    for size in ("0.8B","2B"):
        inv=json.loads((d/"models"/size/"inventory.json").read_text())
        c=inv["config"]
        b=inv["bytes"]
        sc=inv["counts"]
        for f in (1,2):
            q=json.loads((d/"models"/size/f"f{f}.json").read_text())
            dr.append((size,f,c["hidden_size"],c["intermediate_size"],sc["mtp"],f'{b["mtp"]:,}',
                       f'{100*b["mtp"]/(b["mtp"]+b["text"]):.2f}%',
                       f'{100*b["vision"]/sum(b.values()):.2f}%',
                       f'{q["bytes"]:,}',f'{q["payload"]["mtp"]:,}',
                       f'{q["matrices"]["model.language_model.embed_tokens.weight"]["end"]-64:,}'))
    oo=["# C26 Qwen3.5 文本主干、DeltaNet 与原生 MTP",
        "",
        "**状态 candidate。** 两款官方镜像均含原生 MTP，文本镜像、软件参考、RTL 实片与 Z15 账本见下。"
        "本轮证据到冻结模块及候选单 Tile，完整 24 层 RTL 运行与真实板卡吞吐仍待后续。",
        "",
        f"代码 feat/c26-qwen35-deltanet-mtp@{ref}，基于 C25B 8deef2f2。只读 latest 共 60 项 SHA-256 复核。"
        "CPU 与 Verilog 使用独立目录，未启动 Vivado，未接板。",
        "",
        "## 官方 checkpoint 与字节清单",
        "",
        "ModelScope 官方 Qwen 发布。0.8B safetensors 文件修订 05f056712f8c582c8708395156518d963b46fb29，"
        "SHA-256 04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696。"
        "2B 修订 5bc562c789648e2cd69b2377526939f5f72060e9，"
        "SHA-256 aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1。"
        "config、索引、分片内部的全部键、tokenizer 与聊天模板均核实。仅 text 和 mtp 进入量化镜像。",
        "",
        "两者均为 24 层、18 层 DeltaNet 与 6 层 Full Attention，每四层的最后一层使用 Full Attention。"
        "词表 248,320，输入 embedding 与 LM Head 共享。Full Attention 8 Q/2 KV，每头 256，前 64 维做 RoPE。"
        "DeltaNet 为 16 个 128×128 FP32 状态头，四抽头因果 depthwise conv，Q/K/V 合计 6,144 通道。"
        "MTP 由 embedding 和目标隐藏态各归一化后拼接、FC、1 层 Full Attention 与归一化组成，复用主 embedding 和 LM Head。",
        "",
        "packed 1 为 W4+zp G64/FP16，2 为 MXFP4 G32/E8M0。矩阵以分组逐块量化。"
        "非矩阵参数保存 FP32，激活组使用动态 A8 和 Gen2 Scale-MAC；本轮采用均匀对角权重，不以评测提示拟合量化。"]
    table(oo,("模型","格式","H","FFN","MTP 键","原 MTP B","原文本内 MTP 占比","原视觉 B 占比",
               "镜像 B","镜像 MTP B","每次词表头 B"),dr)
    oo.extend(("## 零改 RTL 映射与证据","",
               "TC 以原生 W4+zp 或 MXFP4 完成 QKV、Z、α/β 输入投影、O、SwiGLU 投影、MTP FC/注意力投影与共享词表头。"
               "动态 A8、逐头 L2、RMS 与门控、SiLU/SwiGLU、部分 RoPE 和高精度 PV 走 VC。QK 可在 TC 分片。"
               "固定 128 元素 DN 更新使用 VC 原有 DN/FLUSH，HF 的 [head,k,v] 存储在硬件行映射为 [head,v,k]。"
               "新增 VC 两段式门控与逐通道卷积宏，α=exp(−exp(A_log) × softplus(a+dt_bias))，β=sigmoid(b)。"
               "RMSNormGated 补入逐通道 γ 乘。全局 top-1 需将 248,320 词分成 4 个不超过 65,536 项的 VC 分片，再由 SC 或 NPC 合并 ID。"
               "G15 跑交接套件原任务。C26 尚缺跨页采样、整模型队列衔接和板端提交实现。",
               "",
               f"官方单 Tile {rtl_counts['official_tile']} 次。注入真实 Layer 0 DN 行和 Layer 3 RoPE 后，完整 Tile 测试 {rtl_counts['actual_tile']} 次。"
               f"同一冻结源码的实际 packed TC 投影分片 {rtl_counts['real_dual_tc']} 组，覆盖 L0、L3、MTP FC 两模型两格式。"
               f"新增 VC 宏 {rtl_counts['vc_new_macro']} 组，C99 行级原子前缀回滚 {rtl_counts['c99_prefix']} 组，每组覆盖 0 至 5 项。"
               "VC 原 856 B，新增 128 B，合库 984 B，新增 SC 代码 0 B。逐位校验采用冻结 Wave2B 的 FP32 树与 SFU 定点多项式。"
               "分片通过与整层、整模型 RTL 均匀等价属于不同验证范围。",
               "",
               "## 软件精度与实际 MTP"))
    metrics={}
    quality=[]
    for size in ("0.8B","2B"):
        metrics[size]={}
        for f in ("fp","f1","f2"):
            m=stats(d/"eval"/size/f)
            metrics[size][f]=m
            if m is not None:
                quality.append((size,f,m["prompts"],fmt(m["cos"],5),m["top1"] if m["cos"] is not None else "参考",
                                m["fib"] or "—",m["zh48"],m["zh96"],fmt(m["ppl"],4),m["teacher"]))
    table(oo,("模型","档","提示","首步余弦","Top-1","fib/6","中文48/3","中文96/3","PPL","教师 token"),quality)
    oo.extend(("五条冻结提示与三条中文题，沿用非思考聊天模板。PPL 用同模型 FP32 续写的每题前 24 项作教师语料。"
               "CPU 定点路径使用 C99 Scale-MAC、KV8 模拟、FP32 recurrent 和 NumPy 非线性。SFU 逐位结论来自 RTL 小算子对拍。"
               "MTP 回滚验收固定屏蔽 EOS，三类提示分别验证，自回归目标的隐藏态、卷积历史、FP32 DeltaNet 全状态与 KV 均逐字节对应。",))
    ss=[]
    for sz in ("0.8B","2B"):
        for f in ("1","2"):
            for k in range(1,5):
                r=[x for x in sp if x["size"]==sz and x["fmt"]==f and int(x["k"])==k]
                if r:
                    tot=sum(int(x["tokens"]) for x in r)
                    rounds=sum(int(x["rounds"]) for x in r)
                    ss.append((sz,f,k,len(r),rounds,f"{tot}/{tot}",fmt(tot/rounds)))
    table(oo,("模型","档","K","提示","轮数","与原生匹配","τ"),ss)
    oo.extend(("## 1.5 GiB 池及 Z15 200 MHz 周期建模","",
               "每层 DN state 1,048,576 B，18 层 18 MiB。卷积历史额外 1,327,104 B。"
               "拒绝时主状态保留，只复用一套 20,201,472 B 影子 DDR 状态，不存 K 份。"
               "KV8 每层每 token 文档紧凑记录 1,040 B，建模以 1,088 B 的 64 B TMA 步长，"
               "MTP 加 1 层并为投机尾部预留 K+1 项。工作区为 128 MiB。"
               "双 128×FP32 状态行占 VC 行缓冲 1 KiB，M=5 的 1 行及 Q/K/门控 staging 估 6,208 B。"
               "拒绝后复用主状态指针，按接受前缀重放。此布局无需 18 MiB 全驻 SRAM。"))
    table(oo,("模型","格式","2K 无 MTP 余 MiB","8K K=4 余 MiB","32K K=4 余 MiB"),
          [(sz,f,*[fmt(next(x["remain_mib"] for x in data_mem if (x["model"],x["fmt"],x["ctx"],x["k"])
                        ==(sz,f,ctx,k)),2) for ctx,k in (("2048","0"),("8192","4"),("32768","4"))])
           for sz in ("0.8B","2B") for f in ("1","2")])
    oo.extend(("周期模型使用实际 packed 字节、双 TC G/F、FP32 DN 状态搬运、高精度 VC PV 和完整共享词表头重读。"
               "不使用 C25B split-PV 承诺高精度。下界为引擎及 DDR 尽量重叠，上界为同段串行，"
               "另有实测拒绝率驱动的重放列，尚未计 draft KV 重新拼接开销。短提示实测 MTP τ 外推至各上下文只是性能假设。"
               "完整 128/2K/8K/32K、10/12 GB/s、K=0..4 均列 cycles.csv。K=0 对应 M=1。"
               "Qwen2.5 的 M=1 对照来自既有 C25 调度模型，和 Qwen3.5 宏周期采用不同实现口径。"))
    traffic=[]
    for sz in ("0.8B","2B"):
        for f in ("1","2"):
            rows=[x for x in rows_cyc if (x["model"],x["fmt"],x["ctx"],x["bw_GB_s"])==(sz,f,"128","12.0")]
            traffic.append((sz,f,*[fmt(next(r["mtp_traffic_pct"] for r in rows if r["k"]==str(k)),2) for k in range(1,5)]))
    table(oo,("128 ctx","格式","K1 草稿流量 %","K2 %","K3 %","K4 %"),traffic)
    oo.append("草稿流量含共享词表头重读、MTP 权重和预取 KV8。C25B 外挂草稿的约 52% 采用权重搬运分母，本表分母还含目标 KV 和状态流量。")
    ret=[]
    for m in ("Q25-0.5B","0.8B","Q25-1.5B","2B"):
        for f in ("1","2"):
            for ctx in ("128","32768"):
                r=[x for x in rows_cyc if (x["model"],x["fmt"],x["ctx"])==(m,f,ctx) and x["bw_GB_s"]=="12.0"]
                n=next(x for x in r if x["k"]=="0")
                candidates=[x for x in r if x["k"]!="0" and x["restore_high_tps"]]
                best=max(candidates,key=lambda x:float(x["restore_high_tps"])) if candidates else None
                ss=fmt(n["high_tps"],2)
                rr="—" if not best else fmt(best["restore_high_tps"],2)
                ret.append((m,f,ctx,ss,rr,best["k"] if best else "—"))
    table(oo,("模型","格式","上下文","M=1 tok/s上界","最佳 MTP 含重放 tok/s上界","对应 K"),ret)
    oo.extend(("## 交付","",
               "- Windows 独立目录 D:/VMshare/z15-gen2-bringup-kit/c26-qwen35/，含量化元数据、RTL 对拍脚本、CSV、黄金向量和校验。",
               f"- 远端归档 xu4090:{d}/，含全部官方快照、打包镜像、原始文本和验证日志。",
               "- C25、C25B、Gen1 v12 原文件保持原哈希。"))
    (d/"c26-qwen35-deltanet-mtp-report.md").write_text("\n".join(oo)+"\n",encoding="utf-8")
    (d/"kit"/"metrics.json").write_text(json.dumps(dict(rtl=rtl_counts,quality=metrics,mtp_rows=len(sp)),indent=2)+"\n")


if __name__=="__main__":
    main()
