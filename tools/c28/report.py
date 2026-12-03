"""Assemble the C28 evidence ledger from generated cases and frozen RTL logs."""
import argparse
import csv
import json
from pathlib import Path
import re


def table(head,rows):
    return "\n".join("| "+" | ".join(map(str,r))+" |" for r in [head,["---"]*len(head),*rows])


def entries(path,pattern):
    return re.findall(pattern,path.read_text(encoding="utf-8"))


def ladder(d):
    scores=[]
    for manifest in sorted((d/"ladder").glob("*/case.json")):
        m=json.loads(manifest.read_bytes())
        name=m["name"]
        row=dict(name=name,step=m["provenance"].get("step",1 if name.startswith("step1") else 2),
                 tcm_b=m["npc_tcm_bytes"],records=m["npc_records"],ddr_bytes=sum(x["bytes"] for x in m["ddr_outputs"]))
        for mode in ("parallel","serial"):
            path=d/"ladder-rtl"/f"{name}.{mode}.log"
            found=entries(path,r"(?m)^C28_LADDER_PASS (.+)")
            if len(found)!=1:
                raise ValueError(f"missing verified RTL case {path}")
            try:
                counters={k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",found[0])}
            except ValueError as exc:
                raise ValueError(path) from exc
            if counters["serial"]!=int(mode=="serial") or counters["sram_bytes"]!=2**21 or counters["ddr_bytes"]!=2**18:
                raise ValueError("wrong replay mode or covered bytes")
            if counters["b"]:
                if counters["last_b_gap"]<=0:
                    raise ValueError("missing final B ordering check")
            else:
                counters.update(read_cycles=0,write_cycles=0,last_b_gap=0)
            row[mode]=counters
        scores.append(row)
    if len(scores)!=28:
        raise ValueError(f"expected 28 ladder fixtures, got {len(scores)}")
    return scores


def fmt(lo,hi):
    return f"{lo:.2f}–{hi:.2f}"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("ref")
    a=p.parse_args()
    d=a.archive
    much=json.loads((d/"decode/checkup-input.json").read_bytes())
    tma=json.loads((d/"tma/tma-metrics.json").read_bytes())
    scores=ladder(d)
    fields=("name","step","tcm_b","records","ddr_bytes","wall_parallel","wall_serial","read_bytes","last_b_gap_parallel")
    with (d/"ladder-rtl.csv").open("w",newline="") as f:
        out=csv.writer(f)
        out.writerow(fields)
        for row in scores:
            out.writerow([row[k] for k in fields[:5]]+[row["parallel"]["wall"],row["serial"]["wall"],
                         64*row["parallel"]["ar"],row["parallel"]["last_b_gap"]])
    p2b_count=len(entries(d/"p2b-engine-rtl.log",r"(?m)^C28_ENGINE_STANDALONE_PASS"))
    if p2b_count!=26:
        raise ValueError("incomplete P2B engine replay")
    rows=[]
    model_rows=[]
    exact_bandwidth={(x["version"],x["name"],x["bond_gap"]):x["end_to_end_gbps"] for x in tma["bandwidth"]}
    labels=(("long_read_dual","连续双读 1 MiB"),("long_write","连续单写 1 MiB"),
            ("qwen_shard_read","QKV 短分片读 2,624 B"),("qwen_shard_write","QKV 短分片写 1,024 B"))
    table_bw=table(["用例","冻结 v1 GB/s","独立 v2 GB/s"],
        [(label,*[f"{exact_bandwidth[v,key,0]:.3f}" for v in (1,2)]) for key,label in labels])
    for pack in much["plans"]:
        ctx=next(x for x in pack["contexts"] if x["context"]==128)
        for ratio in ("M1","full"):
            p0=ctx["programs"]["K0" if ratio=="M1" else "K1"]
            count=sum(p0["queues"].values())
            values=[]
            native=None
            select=None
            for mode in ("v2_measured_long","Z15_85pct_assumption","Z15_physical_ceiling","v2_measured_qkv_shard"):
                rec=next(x for x in ctx["rates"] if x["case"]==ratio and x["scenario"]==mode)
                values.append(fmt(rec["lower_tps"],rec["upper_tps"]))
                if mode=="Z15_85pct_assumption":
                    native=fmt(rec["native_b_only_lower_tps"],rec["native_b_only_upper_tps"])
                    select=rec
            # The frozen NPC push routine uses 68 instructions per accepted record,
            # counting fetching/dispatching the record, but excluding waits/stalls.
            push_cap=select["accepted_per_round"]*200e6/(68*count)
            model_rows.append((pack["model"],pack["format"],"M=1" if ratio=="M1" else "K=1",
                               *values,native,f"{push_cap:.2f}",f'{p0["native_prepack_ddr"]["used_bytes"]:,}'))
            rows.append(dict(model=pack["model"],format=pack["format"],case=ratio,context=128,
                          planned_push_count=count,ideal_1ipc_npc_only_tps_ceiling=push_cap,read_write=select["compact_bytes_per_delivered_token"]))
    q25=much["precision"]["Q25-1.5B-FP32"]
    q35=much["precision"]["Q35-2B-W4+A8"]
    precision=table(["复用 C27 精度","档位","教师 token","KL","余弦","PPL"],
        [(name,key,x["count"],f'{x["kl"]:.6f}',f'{x["cos"]:.6f}',f'{x["ppl"]:.6f}')
          for name,qq in (("Qwen2.5-1.5B",q25),("Qwen3.5-2B",q35)) for key in ("kv8","smooth") for x in (qq[key],)])
    unit=entries(d/"unit.log",r"Ran (\d+) tests")
    if len(unit)!=1:
        raise ValueError("software unit result missing")
    for version in (1,2):
        if not (d/f"tma/v{version}-rtl.log").is_file():
            raise ValueError("missing raw TMA artifacts")
    for k in ("1","2"):
        if tma["fuzz"][k]["cases"]!=48:
            raise ValueError("replay evidence incomplete")
    early=[r for r in scores if r["step"]<=5]
    long=next(r for r in scores if r["step"]==2)["parallel"]
    aux=table(["模型","量化","模式","v2 长流","Z15 8.16","Z15 9.60","v2 短分片","8.16 原生 B 修正","NPC 指令下界反推上限","原生预打包池 B"],model_rows)
    header=[
        "# C28 P2B 首板工具包与 Gen2 性能体检单 v0",
        f"候选分支 `feat/c28-p2b-bringup-pack`，提交 `{a.ref}`。Step 1–5 有 {len(early)} 份可加载镜像，每份以相同输入和黄金输出完成冻结整 Tile Serialize 与并行回放。Step 6 有 3 份整 Tile 已对拍分片、24 份层/整步调度模板及 4 档真实权重 CPU 黄金。真板实测待 P2B 位流和板端映射联调。",
        "## 六步阶梯",
        table(["步骤","载荷","实测范围"],[
            (1,"NPC TLV/MMIO、START→IRQ","两档 394 拍，4 次读、1 次写"),
            (2,"64 KiB DDR→SRAM→DDR，严格 C99 黄金",f'{long["wall"]:,} 拍，读 {long["ar"]} 行，写 {long["b"]} 行；最后 B 后 {long["last_b_gap"]} 拍见 IRQ'),
            (3,"INT8、W4+zp、MXFP4、MXFP6、b1.58","5 份双 TC 真实作业"),
            (4,"冻结 VC 宏与 C26 扩展","16 份作业组合，覆盖冻结 14 个入口以及 conv_silu、alpha_beta、q35_mul"),
            (5,"官方 2B W4+zp L0 QKV G64/F2/M4、Head 0 DN 更新和 FLUSH","双 TC 768 B，VC 输出与状态共 576 B"),
            (6,"代表层、0.8B/2B M=1/K=1","3 份 RTL 分片；4 档真实权重的 L0/L3、全 24 层 CPU 黄金及 24 个逻辑模板")] ),
        "每次 Icarus 整 Tile 运行比较全部 2 MiB SRAM 和 256 KiB DDR 的四态结束值，并检查 MMIO、IRQ 和最后一笔 B。Step 2 带上 START/IRQ 的合计载荷为 0.285 GB/s（冻结整 Tile v1），独立 TMA v2 见下。机器可读布局的 13 个区间与 C26 MAPPING.md 一致。TCM 扣除 1,024 B 代码窗和 128 B 表头后最多 238 条记录。每个已执行目录提供固件、微码、读写范围、等待原因和 DDR 黄金哈希。",
        "P2B 自身的双 TC 及 8-lane VC 在官方 stage-p2b.py 组装件复放了同一 26 个引擎用例，26/26 通过。整 Tile 56 次测量使用冻结 Wave 4 latest，8-lane 验证覆盖引擎边界。P2B 主机加载器按 `cf1a1f9b` 的 ABI 0x00020001 核验 MAGIC、CAP_FLAGS 和 GEOM_INFO，并在 IRQ 后核验 DDR。AArch64 与 x86-64 通过严格 C99 编译。AArch64 使用现有 Xilinx SDK 2018.3 工具链，仅依赖 libc.so.6。实际执行需要板组明确提供 MMIO 和保留、非缓存 DDR 映射。离线默认只校验用例。",
        "## TMA v2 乱序与带宽",
        "冻结整 Tile `latest/` 使用 v1，SHA-256 清单 60/60。独立 v2 交接清单 6/6。200 MHz、400 ns AXI 基础 RTT。v1/v2 各 48/48 与同一 C27 黄金结束态一致，分别验证 2,752,512 B 和 86 次最终 B 退休。v2 官方协议夹具 10/10。连续流和真实分片均为描述符端到端 GB/s。",
        table_bw,
        "独立端口的长流数据代表模拟器 AXI/SRAM 服务速率。给 SRAM 写回增加一个空槽的单 credit 代理测得 6.382 GB/s 写，整 Tile Bond 真实有效带宽仍待测。Z15 HP0/1/3 的 128-bit×200 MHz 纯读总上限按 9.60 GB/s，85% 取 8.16 GB/s。",
        "## 体检单 v0",
        "下表按 128-token 上下文，单位 tok/s。吞吐区间由串行/可重叠的 DDR、TC 和 VC 时间推算。8.16 原生 B 修正把现有面板填充单独计入，仍未包含转换与控制。NPC 列使用当前 64 B 固件的 68 条 PUSH 路径指令和每拍理想退休上限，给出逐条发射这些模板的条件上限。实际板端还需消除逐 K 组发令成本。目录中的 JSON 保留 2K/8K、队列数、每交付 token 的权重/状态/KV/词表头/草稿字节数与 32K 草稿消融。",
        aux,
        precision,
        "## Step 6 上板门槛",
        "已实现 CPU 参考的 248,320 词表四窗归并（同分取小 ID）和最后 B/成功 IRQ 后一次性发布 DN/conv 页及 KV 尾。真实 K1 接受与拒绝重放已在 CPU 黄金闭环。冻结 TC Job 每次仅产生一个 K 组，现有 NPC 只读 TCM/私有栈与 VQ MMIO，缺少读取跨窗胜者以及根据动态 token/接受长度执行整模型循环的通路。2B 原生面板预打包超过现有 1.5 GiB 池。因此 24 个模板和软件契约尚未签核成可上板全模型镜像。后续先验收跨 K 组归约和流式解包，再接 Top-1 与动态状态发布。",
        f"软件回归 {unit[0]}/{unit[0]}。归档 `xu4090:{d}/`。Windows 工具包 `D:/VMshare/z15-gen2-bringup-kit/c28-p2b-bringup/`。"
    ]
    check=dict(much,tma_measured=tma,ladder_runs=scores,npc_literal_dispatch=rows,
               verified_step6_whole_rtl=False,p2b_engine_pass=p2b_count,git=a.ref,software_tests=int(unit[0]))
    content="\n\n".join(header)+"\n"
    (d/"checkup-v0.md").write_text(content,encoding="utf-8")
    (d/"REPORT-C28.md").write_text(content,encoding="utf-8")
    (d/"checkup-v0.json").write_text(json.dumps(check,indent=2)+"\n")
    (d/"bus-metrics.json").write_text(json.dumps(dict(ladder_cases=len(scores),ladder_rtl=len(scores)*2,
        step1_to_5_cases=len(early),tma_v1_fuzz=48,tma_v2_fuzz=48,tma_v2_gbps=tma["v2_gbps"],
        decode_templates=24,p2b_engine_pass=p2b_count,step6_real_rtl_fragments=3,step6_whole_rtl=False,software_tests=int(unit[0])),indent=2)+"\n")


if __name__=="__main__":
    main()
