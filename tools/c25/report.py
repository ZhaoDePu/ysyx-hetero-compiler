"""Render a report from verified archived C25 evidence."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


def read(path):
    with path.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("revision")
    args=p.parse_args()
    a=args.archive
    meta=dict(npc_tcm_bytes=1344,npc_executable_bytes=304,npc_elf_bytes=1472,ucode_bytes=856,
              dequant_bytes=24,unit_tests=205,stage0_files=60,tc_rtl_vectors=10,
              vc_golden_datasets=16,real_weight_tc_rtl_tiles=2,integrated_wave4=False,board_validated=False)
    lines=["# C25 Valence-RT Gen2 候选交付","",
           "**candidate。** Stage 0 固件、VC 工具链、五格式打包和离线套件通过。真核跑通 Stage 0 DDR/SRAM 回环。完整 TC/VC/NET VQ 载荷、运行中的接受数及整 Tile 提交接口待 Wave 4，实体板 Gen2 验证待位流。","",
           "## 接口与固件","",
           "- 架构规范 v2.0.1-frozen。Stage 0 交接绑定 B2-asic-valence-s28-gen2-a12@f9cf9bd9e4833020a158e4da2862f44e8dc89816，清单 60/60。NPC 原件为 5e8949375bc71d3f872bfc1602d36c5525628da1。旧套件继续使用原有加载流程。",
           "- Clang rv32e/ilp32e。304 B 指令、76 条、1,344 B TCM 镜像、1,472 B ELF32，RVE 0x8。白名单只接受规定字段、RV32E 低 16 个寄存器与 32-bit 指令。1 KiB 私栈为 0x4000–0x43ff。",
           "- 真核 + VQ + TMA + Bond 完成 64 B 回环，AXI B 延迟 70 拍时不提前退休。队列 stub 上，5 种接受前缀及 TMA 配置分别通过并行、Serialize 和 Watchdog，共 6 个镜像。Stage 0 无喂狗 MMIO，Watchdog 阈值和 Serialize 由主机端口配置。",
           "- 七队列、深 8、256-bit 描述符及 32-bit 票号按照交接编码。固件目前从 TCM 读预置接受数，并在选择/回放及栅栏后发布；端到端动态接受数和全模型原子提交留待 Wave 4。",
           "- VC 主库 856 B、14 入口、214 字逐位一致。Stage 0 Icarus 复跑 13 类、16 组 C 黄金及 256 连拍 ×16 lane 通过。独立 Q16 Dequant 24 B 经真实 VC RTL 验证，两库共 880 B。原生 Top-K 索引为 16 bit，全词表 151,936 词需分片并归并全局 ID。","",
           "## 真实模型精度与投机解码","",
           "SDK 五格式 INT8 / W4+zp / MXFP4 / MXFP6 E2M3 / b1.58 的 Stage 0 线号为 0 / 2 / 3 / 4 / 5。F=1/2、M=4 的十组 SDK→双 TC RTL 用例全部通过，两种真实 1.5B LM Head 的 F=2 分片亦逐位通过。F=2 只在同一尺度组内对齐两个 DOT4 面板。E3M2 可无损重分组时转 INT8+E8M0，其余显式拒绝。",
           "1.5B 和 0.5B 使用官方 BF16 checkpoint，SHA-256 分别为 dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee 和 fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe。0.5B 从官方 ModelScope 镜像取回后核验。复用 C12/C23 校准矩，SmoothQuant α=0.6。W4+zp G64/FP16，MXFP4 G32/E8M0。整模型 CPU 回放结合 Wave 1 Scale-MAC 与既有 Q16/KV8 非线性语义。","",
           "| 1.5B | 首步平均余弦 | 首步 Top-1 | 双变量 fib | 中文，48-token | 教师强制 PPL | 同位自由生成 token | 镜像 B |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    imgs={}
    for key in ("fp32","1","2"):
        path=a/f"quality-{key}"
        rows=read(path/"ppl.csv")
        n=sum(int(x["tokens"]) for x in rows)
        ppl=math.exp(sum(float(x["nll"]) for x in rows)/n)
        if key=="fp32":
            meta["fp32_ppl"]=ppl
            lines.append(f"| FP32 | 1.00000 | 8/8 | 6/6 | 1/3 | {ppl:.4f} | 参考 | — |")
            continue
        r=read(path/"metrics.csv")
        cos=mean(float(x["cosine"]) for x in r)
        top=sum(int(x["top1"]) for x in r)
        matches=sum(int(x["same_index_fp32"]) for x in r)
        generated=sum(int(x["generated"]) for x in r)
        teacher=sum(int(x["top1_on_corpus"]) for x in rows)
        im=json.loads((a/"model-cache"/f"q15-{key}.json").read_text())
        imgs[key]=im
        meta[f"q15_fmt{key}"]=dict(cosine=cos,top1=top,fib=6,chinese=1,ppl=ppl,teacher_top1=teacher,
                                  teacher_tokens=n,weight_bytes=im["bytes"])
        lines.append(f"| {'W4+zp' if key=='1' else 'MXFP4'} | {cos:.5f} | {top}/8 | 6/6 | 1/3 | {ppl:.4f} | {matches}/{generated} | {im['bytes']:,} |")
    lines += ["","PPL 来自同一套 FP32 续写的 170 个教师强制 token，W4+zp 和 MXFP4 逐步 Top-1 为 146/170、140/170。48-token 中文用例只计青蛙题正确，三个档都答错椅子题、晾晒题未明确回答六条耗时。W4+zp 补至 96 token 才答出 3 小时，MXFP4 仍未完成结论。C23 历史 W4 为 2/3，因而保留精度候选。","",
              "| 目标 | 草稿 | 轮数 | 输出逐 token 等于 M=1 | τ | Draft 搬运占比 |",
              "|---|---|---:|---:|---:|---:|"]
    for model,stem in (("q15","spec"),("q05","spec-q05")):
        for f in (1,2):
            rows=read(a/f"{stem}-{f}.csv")
            gen=sum(int(r["delivered"]) for r in rows)
            eq=sum(int(r["matched"]) for r in rows)
            assert eq==gen
            nr=sum(int(r["rounds"]) for r in rows)
            db=sum(int(r["draft_weight_bytes"]) for r in rows)
            tb=sum(int(r["ideal_batched_target_weight_bytes"]) for r in rows)
            pct=100*db/(db+tb)
            meta[f"{model}_spec{f}"]=dict(tokens=gen,matching=eq,rounds=nr,tau=gen/nr,draft_share_pct=pct)
            df=1 if model=="q15" else 3-f
            lines.append(f"| {'1.5B' if model=='q15' else '0.5B'} {'W4+zp' if f==1 else 'MXFP4'} | "
                         f"0.5B {'W4+zp' if df==1 else 'MXFP4'} | {nr} | {eq}/{gen} | {gen/nr:.3f} | {pct:.2f}% |")
    lines += ["","固定输出区间屏蔽 EOS。M=4 上限 3 个草稿加 1 个纠正或奖励，τ 统计实际交付。搬运占比用实际草稿发步数和文件字节数计算，目标假定每轮仅流一次。0.5B 档用另一种格式的同一真实模型作草稿。","",
              "| 1.5B 目标 + 0.5B W4+zp 草稿 | 含双方 2K KV8 的字节 | 扣掉额外 128 MiB 工作区后，1.5 GiB 池剩余字节 |",
              "|---|---:|---:|"]
    draft=json.loads((a/"model-cache"/"q05-1.json").read_text())
    for k,im in imgs.items():
        peak=sum(x[key] for x in (draft,im) for key in ("bytes","kv_bytes"))
        lines.append(f"| {'W4+zp' if k=='1' else 'MXFP4'} | {peak:,} | {(3<<29)-peak-(128<<20):,} |")
    lines += ["","## 周期模型与预测","",
              "整数周期调度记录七队列深度、队首顺序、票号、4×512-bit 1R1W、SC 第 4 组 128-bit 侧门及七次有界绕过、TMA、两 TC 与 VC II=1/8 拍。NPC 发令量级来自本轮真核样本，约 594 拍。整模型 trace 以投影宏代表分片，地址冲突检查用 64 B 锚点。DDR 假定传输紧致权重，由硬件适配器为 TC 扩展 64 B 面板。QK 在 TC 建模，PV 保持 C24 门限下所需的高精度 VC 路径，并单列 KV 读取。Wave 4 适配器、尾时和真实内存驻留接入后才可做整 Tile 逐拍验收。",
              "以下表格为外存目标带宽档。按 400 ns RTT 与 64 B 单拍，Z15 10–12 GB/s 需约 63–75 笔等效在途，4T/8T 需约 171/128 笔。原生 32 ID 单拍口径另列 CSV。高档吞吐依赖 burst 或更大等效在途深度。",
              "", "| Z15 Gen2 200 MHz，128 ctx | M=1 tok/s，10–12 GB/s | M=4 tok/s，10–12 GB/s |","|---|---:|---:|"]
    rs=[r for r in read(a/"cycles"/"gen2-performance.csv") if r["transport"]=="bandwidth-target"]
    for q in ("q05","q15"):
        for f in (1,2):
            x=[r for r in rs if r["model"]==q and int(r["fmt"])==f]
            values=["–".join(f"{float(r['tok_s']):.2f}" for r in x if int(r["m"])==m) for m in (1,4)]
            lines.append(f"| {'0.5B' if q=='q05' else '1.5B'} {'W4+zp' if f==1 else 'MXFP4'} | "+ " | ".join(values)+" |")
    lines += ["","Gen1 对照为 C22C 冻结 P22B 0.5B S3-H2 约 7.01 PL tok/s，以及 C24 的 1.5B v14 Op14 下沉建模 6.81–9.04 tok/s。证据范围和模型格式不同，Gen2 表用于独立工程预估。","",
              "| S28，32K，SS 501 MHz | 格式 | M=1 tok/s | M=4 tok/s | M=8 tok/s | M4 DN 暴露 |",
              "|---|---|---:|---:|---:|---:|"]
    for t in (4,8):
        for f in (1,2):
            x={int(r["m"]):r for r in rs if r["model"]=="q27" and r["mhz"]=="501" and int(r["tiles"])==t and int(r["fmt"])==f}
            values=[f"{float(x[m]['tok_s']):.2f}" for m in (1,4,8)]
            lines.append(f"| {t}-Tile | {'W4+zp' if f==1 else 'MXFP4'} | "+
                         " | ".join(values)+f" | {float(x[4]['dn_exposed_pct']):.2f}% |")
    lines += ["","S28 使用 Qwen3.5-27B 形状模型、144 MiB FP32 DeltaNet 状态，M4/M8 假定 τ=2.25/3.50，未加载 27B MTP checkpoint。TT 705 MHz、完整逐层 trace 及 32 ID 与目标带宽两档见 CSV。","",
              "## 黄金套件与复现","",
              "- firmware/ 含 NPC ELF/BIN 与指令审计、VC 主库与 Q16 Dequant、五个前缀夹具。",
              "- golden/ 含 SDK 双 TC 十组、Stage 0 13 类 VC 与 FP32 DN 官方向量，以及真实 1.5B 双格式 Layer 0 的 106,752 B 隐藏态和 KV8。C99 与 Python 各验证五种前缀回滚。",
              "- check/ 提供标准库 Python、严格 C99、可选真实 vpack 的独立回放。rtl-tests/ 含本轮 Icarus 测试源码。",
              "- MANIFEST.sha256 校验套件。归档留存完整日志和大模型镜像，Windows 仅同步轻量套件。",
              f"- 提交 feat/c25-gen2-runtime-sdk@{args.revision}。远端归档 xu4090:{a}/。",""]
    (a/"c25-gen2-runtime-sdk-report.md").write_text("\n".join(lines),encoding="utf-8")
    (a/"c25-metrics.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()
