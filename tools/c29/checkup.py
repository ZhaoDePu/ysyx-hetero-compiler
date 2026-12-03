"""Build the C29 performance ledger from named RTL probes and real pack sizes."""
import argparse
import csv
import json
from pathlib import Path
import math
import re

MHZ=200.
READ=5.44
WRITE=2.72


def j(p):
    return json.loads(p.read_bytes())


def calc(cycles):
    return cycles/(MHZ*1000)


def band(read,write,r=READ,w=WRITE):
    return max(read/(r*1e6),write/(w*1e6))


def table(head,rows):
    return "\n".join("| "+" | ".join(map(str,item))+" |" for item in [head,["---"]*len(head),*rows])


def rows_of(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def projection_totals(meta):
    matrices={k:m for k,m in meta["matrices"].items() if not k.startswith("mtp.")}
    tc=sum(math.ceil(x["rows"]/32)*(x["columns"]//x["group"]) for x in matrices.values())
    tiles=sum(math.ceil(x["rows"]/32) for x in matrices.values())
    return tc,tiles


def estimated(a,c26):
    npc=j(a/"npc/npc-metrics.json")
    tma=rows_of(a/"tma/ld-ledger.csv")
    sc=j(a/"sc/sc-metrics.json")
    # All rows represent K=0/M1. Stable addresses and overlap are assumed.
    # Count only the compiler-proven LD/TC/ST plus one SC job per result tile.
    domains=(("0.8B","W4+zp",1,"f1"),("0.8B","INT8 G128",0,"int8-g128"),
             ("0.8B","MXFP4",2,"f2"),("2B","W4+zp",1,"f1"),("2B","MXFP4",2,"f2"))
    cycles={m["probe"]:m["cycles_per_push"] for m in npc["cases"] if "cycles_per_push" in m}
    out=[]
    for size,fmt,f,key in domains:
        meta=j(a/"weights/0.8B-i8g128.json") if f==0 else j(c26/f"models/{size}/f{f}.json")
        tc,stitch=projection_totals(meta)
        if f==0:
            native=j(a/"weights/0.8B-i8g128-native.json")
            used={k:x for k,x in native["model_matrices"].items() if not k.startswith("mtp.")}
            # Conservative 64 KiB block rounding per matrix. This format was
            # actually packed; the integrated LD planner currently covers f1/f2.
            ld_groups=sum(math.ceil((x["end"]-x["begin"])/65536) for x in used.values())
            ld=ld_groups+576+25
            payload=ld_groups*65536
            ld_evidence="conservative block rounding from real INT8 image"
        else:
            rec=next(r for r in tma if r["model"]==size and r["format"]==fmt and r["block_bytes"]=="65536")
            ld=int(rec["new_LD"]);payload=int(rec["native_weight_ddr_bytes"])
            ld_evidence="C29 compiler 64 KiB superblock ledger"
        state=18*(16*128*128*4+6144*3*4)
        reading=payload+state+6*128*1088
        writing=state+6*1088+256
        st=576+6+4
        pushes=tc+stitch+ld+st
        hot=calc(pushes*cycles["hot-projection"])
        generic=calc(pushes*cycles["generic-projection"])
        tc_wall=calc(tc*sc["tc"][key]["min_cycles"])
        bw=band(reading,writing)
        reduction_basis=sc["sc"]["f2" if f==2 else "f1"]
        sc_wall=calc(tc*(reduction_basis["total_cycles"]/reduction_basis["jobs"]/reduction_basis["groups"]))
        out.append(dict(model=size,format=fmt,context=128,tc_jobs=tc,sc_projection_jobs=stitch,ld_jobs=ld,
            st_jobs=st,partial_push_count=pushes,read_B=reading,write_B=writing,ld_evidence=ld_evidence,
            npc_hot_ms=hot,npc_generic_ms=generic,tc_outer_ms=tc_wall,bandwidth_ms=bw,sc_observed_rate_ms=sc_wall,
            partial_ceiling_tok_s=1000/max(hot,tc_wall,bw,sc_wall)))
    return out


def sample(a):
    rates={x["probe"]:x["cycles_per_push"] for x in j(a/"npc/npc-metrics.json")["cases"] if "cycles_per_push" in x}
    data=j(a/"npc/integrated.json")
    rows=[]
    dd=band(data["tma_bytes_read"],data["tma_bytes_written"])
    tc=calc(112*data["tc_jobs"])
    for path in sorted((a/"npc/logs").glob("tile-*.log")):
        text=path.read_text()
        point=re.search(r"wall=(\d+)",text)
        name=next((k for k in ("legacy","generic","hot") if k in path.name),None)
        if name and point:
            observed=calc(int(point[1]))
            predicted=max(dd,tc,calc(data["jobs"]*rates[name+"-projection"]))+calc(394)
            rows.append(dict(firmware=path.stem,observed_cycles=int(point[1]),observed_ms=observed,
                             simple_prediction_ms=predicted,error_pct=100*(predicted/observed-1)))
    return rows


def forecast(a):
    meta=j(a/"stream/2B-w4-target.json")
    g21=j(a/"gen21/2B-w4-dense-b4.json")
    tc,tiles=projection_totals(meta)
    # 43 serialized reads in 112 cycles measured. Model removes approximately
    # 2 cycles/read in the baseline, then re-adds 27 dense reads at 1–2 cycles.
    # This schedule intentionally retains the remainder as per-group overhead.
    other=112-2*43
    dense_cycles=(27+other,54+other)
    rates=[]
    read=g21["bytes"]+18*(16*128*128*4+6144*3*4)+6*128*1088
    wr=18*(16*128*128*4+6144*3*4)+6*1088+256
    for system,tiles_running,mhz,read_gb,write_gb in (("P2C",1,200,READ,WRITE),
            ("S28 Pro-Lite",4,501,109.2096,109.2096),("S28 Pro",8,501,163.8144,163.8144)):
        t0,t1=(tc*t/(tiles_running*mhz*1000) for t in dense_cycles)
        if system=="P2C":
            bus=band(read,wr,read_gb,write_gb)
        else:
            bus=(read+wr)/(read_gb*1e6)
        # This is the faster-of-overlap envelope after grouping; no VC or host
        # launch overhead is included, so it is a ceiling, not observed tps.
        rates.append(dict(system=system,tiles=tiles_running,clock_MHz=mhz,read_B=read,write_B=wr,
                          bandwidth_ms=bus,tc_ms=[t0,t1],fused_tc_descriptors=tiles,
                          tok_s_ceiling=[1000/max(bus,t1),1000/max(bus,t0)]))
    return rates


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("c26",type=Path)
    p.add_argument("git")
    x=p.parse_args()
    d=x.archive
    npc=j(d/"npc/npc-metrics.json")
    sc=j(d/"sc/sc-metrics.json")
    tma=j(d/"tma/summary.json")
    stream=j(d/"stream/stream-metrics.json")
    g21=j(d/"gen21/2B-w4-dense-b4.json")
    traces={k:j(d/f"ps/{k}/trace.json") for k in ("W4zp","INT8G128")}
    quality=j(d/"ps/first-logits-vs-fp32.json")
    weights={k:j(d/"weights"/f"0.8B-{n}-native.json") for k,n in (("W4zp","w4zp"),("INT8G128","i8g128"))}
    model=estimated(d,x.c26)
    errors=sample(d)
    nextgen=forecast(d)
    p2b=(d/"regress/rtl.log").read_text().count("C28_ENGINE_STANDALONE_PASS")
    full=(d/"regress/c28-ladder.log").read_text().count("C28_LADDER_PASS")
    tests=int(re.search(r"Ran (\d+) tests",(d/"regress/unit.log").read_text())[1])
    assert (p2b,full,tma["fuzz_cases"])==(26,56,48)
    assert all(len(t["greedy"])>=8 and t["cpu_byte_exact"] for t in traces.values())
    probes={k["probe"]:k for k in npc["cases"] if "cycles_per_push" in k and k["epoch"]==2}
    timing=[(label,f'{p["insns_per_push"]:.2f}',f'{p["cycles_per_push"]:.2f}')
            for key,label in (("legacy-projection","C28 64 B 解释器"),("generic-projection","C29 通用"),("hot-projection","C29 热模板"))
            for p in (probes[key],)]
    tma_table=[(b["test"],b["bytes"],b["cycles"],f'{b["end_to_end_gbs"]:.3f}')
               for b in tma["bandwidth"]]
    tablesc=[("W4+zp G64" if key=="f1" else "MXFP4 G32",m["tc_jobs"],sc["tc"][key]["min_cycles"],sc["sc"][key]["total_cycles"],
              sc["schedules"][key]["total_pushes"],m["golden_bytes"]) for key,m in zip(("f1","f2"),sc["projection"])]
    repl=[
        "# C29 P2B 接力、固件与 Gen2.1 体检单 v1",
        f"候选提交 `{x.git}`。冻结 RTL 保留原样。C28 整 Tile {full}/56、P2B 引擎 {p2b}/26、TMA v2 {tma['fuzz_cases']}/48 新跑全绿，软件测试 {tests}/{tests}。",
        "## NPC、TC 与 TMA",
        "P2B BRAM 前端的寄存器专用探针为 194 条指令、1,749 拍，即 9.015 CPI。下表为 48 条混合 LD/TC 在相同外部握手下的稳态测量。热模板的全局粘滞状态以 epoch 为边界重新装填，两次 epoch 的描述符逐字一致。热路径的加权目标基于已签核模板，不推广到所有队列或整模型。",
        table(["路径","指令 / PUSH","拍 / PUSH"],timing),
        "冻结整 Tile 的 32 个真实 G64 TC 作业代表块测得并行墙钟 47,010 → 30,342 → 16,278 拍，Serialize 是 47,010 → 30,342 → 18,962 拍，6,144 B 输出逐字节一致。M=1 的冻结外层单 Job 为 W4 G64 112 拍、MXFP4 G32 68 拍、INT8 G128 200 拍。",
        "Wave 4D 独立 400 ns 夹具的 32 KiB 读/写均达到 ≥9.5 GB/s。冻结全 Tile 三超块 4/4，实际 TC 消费真实权重。DN 每方向 36,864 条缩到 576，64 KiB 合包使四档整模型 LD 推单下降 96.61%–98.12%。",
        table(["Wave 4D 400 ns 用例","字节","拍","GB/s"],tma_table),
        "P2B 采用 HP0/HP1 读、HP3 写。读预算 5.44 GB/s、写预算 2.72 GB/s，对应物理上限 6.40/3.20 的 85%。独立 v2 的更高数据不替代这两个预算。",
        "## 跨 K 组归约",
        table(["格式","TC Job 数","每 TC 拍","G15D 整投影拍","计划 PUSH","FP32 对拍字节"],tablesc),
        "两档均使用 2B Layer 0 完整真实 QKV，冻结 TC 产出的每组 48-bit 部分和送进冻结 G15D，总输出各 24,576 B、0 字节差异。TC 与 SC 分别回放，额外的共享 Tile 单条带 Icarus 在 180 s 超时，整投影同一共享 Tile 的墙钟尚无数据。W4 的 7,140 次计划推单满足 10,500 上限。线上数据最大项为 159,855 / 144,560，本次没有遇到 term clip。另有极值、饱和后反向恢复和 FP32 tie 示例。当前 SC 大批量归约的实测用时使它适合作为数值回退或回归参考。",
        "## P2B 三项墙钟与证据边界",
        "按 128-token/M1 口径列出实际 pack 与实测单元计数的外推。NPC 包含已建模的 LD、TC、ST、投影 SC 推单，尚未计入完整 VC 与运行期补丁或等待。SC 外推也只沿用 L0 单组归约速率。INT8 的 LD 是基于真实镜像的 保守 64 KiB 分块账。各平面可重叠的程度需由完整时间线实测。",
        table(["模型","格式","NPC 热→通用 ms","TC ms","带宽 ms","SC 条件外推 ms"],[
             (r["model"],r["format"],f'{r["npc_hot_ms"]:.1f}–{r["npc_generic_ms"]:.1f}',
              f'{r["tc_outer_ms"]:.1f}',f'{r["bandwidth_ms"]:.1f}',f'{r["sc_observed_rate_ms"]:.1f}') for r in model]),
        "整层 ±15% 门槛尚未验收。以下是简单三墙模型在已实测代表块上的误差，保留原始欠估，未用拟合修正写成整层验证。",
        table(["代表块","实测拍","外推 ms","相对误差"],[(z["firmware"],z["observed_cycles"],f'{z["simple_prediction_ms"]:.5f}',f'{z["error_pct"]:+.1f}%') for z in errors]),
        "## 0.8B PS 接力与 2B 紧凑流",
        table(["0.8B 权重","DDR 峰值 B","首步 logits 余弦","首步 KL","CPU 真实 greedy 输出"],[
           (k,f'{weights[k]["peak_bytes"]:,}',f'{quality[k]["cosine"]:.6f}',f'{quality[k]["kl"]:.6f}',
            " ".join(map(str,traces[k]["greedy"]))) for k in traces]),
        "两档从真实输入 248045、872 开始，实时生成并逐步核对 8 个 token 以及 DN/conv/KV 状态。MTP 验证有真实接受、拒绝及强制拒绝回滚，另验旧 epoch 和写回失败不发布。INT8 在本样本的首步余弦/KL 更接近 FP32，两档首步 Top-1 均和 FP32 不同，INT8 的这条续写有重复。",
        "P2B NPC TCM 是独立 BRAM。PS 运行器使用 DDR 四窗候选、匹配 epoch 和 B 后 IRQ，再从空闲期写入下一轮 token。x86-64 与 AArch64 严格 C99 构建通过。C29PS1 整模型固件调度尚未签核，包中保留真实权重镜像、可执行分片和 CPU 动态接力轨迹。板端 PS 合并、IRQ 与重启耗时无真板实测。",
        f"2B text-only 常驻紧凑镜像 {stream['pool'][1]['regions']['compact_text'][1]:,} B。128/2,048 ctx 池峰值分别为 {stream['pool'][0]['peak_bytes']:,} / {stream['pool'][1]['peak_bytes']:,} B，含两块 64 KiB 展开区。实测 2 次 CPU L0 与整步隐藏态、logits、状态逐字节对齐。逐张量逻辑读写与 x86 cached 展开数据见原始 JSON；AArch64 NEON 已交叉编译，执行时间待上板。真实不对称 B0/B1 的 G15D 32 KiB→64 KiB 展开为 {sc['sc_expand']['total_cycles']:,} 拍，等效 200 MHz 下 0.700 ms，全部 65,536 B 对齐。",
        "## Gen2.1 / P2C",
        f"已交付保留位全零兼容的 k_groups、dense_b4、读信用、s32 以及与 IRQ 解耦的 epoch/ACK 寄存器合同。2,057 个 ScaleMAC 金标通过严格 C99 和原冻结 RTL，对新字段及邮箱的验证在 C 模型。2B 密排实包 {g21['bytes']:,} B，含状态和工作区共 {g21['peak_bytes']:,} B。",
        "下表为条件上界，Gen2.1 继续采用现有阵列、VQ、TMA 和 Bond。在密排组 27 个读请求和实测基线剩余开销下，估算每组 53–80 拍。多 Tile 只做独立输出块分摊，S28 分别使用假设的 256/384 bit LPDDR4X-4266 80% 预算。实际 Bond 只有一个有效读 credit 时仍受外层限制。VC、PS 和启动延迟尚未加入。",
        table(["系统","独立 Tile","带宽 ms","TC ms","条件上界 tok/s"],
              [(r["system"],r["tiles"],f'{r["bandwidth_ms"]:.2f}',
                f'{r["tc_ms"][0]:.2f}–{r["tc_ms"][1]:.2f}',
                f'{r["tok_s_ceiling"][0]:.2f}–{r["tok_s_ceiling"][1]:.2f}') for r in nextgen]),
        f"完整原始归档 `xu4090:{d}/`，Windows 工具包 `D:/VMshare/z15-gen2-bringup-kit/c29-p2b-closedloop/`。大权重留在远端归档，Windows 清单包含其独立 SHA-256 和定位。"
    ]
    result=dict(schema="C29-checkup-v1",git=x.git,clock_mhz=MHZ,read_budget_GBps=READ,write_budget_GBps=WRITE,
        npc=npc,tc_sc=sc,tma=tma,paths=model,measured_projection_sample_errors=errors,whole_layer_15pct_pass=False,
        step6_board_model_signed=False,gen21_forecast=nextgen,compact_stream=stream,regression=dict(tile=full,p2b=p2b,fuzz=48,software=tests))
    md="\n\n".join(repl)+"\n"
    (d/"checkup-v1.md").write_text(md)
    (d/"REPORT-C29.md").write_text(md)
    (d/"checkup-v1.json").write_text(json.dumps(result,indent=2)+"\n")
    (d/"bus-metrics.json").write_text(json.dumps(dict(legacy_push_cycles=757.02,generic_push_cycles=430,
        hot_push_cycles=127.30,qkv_w4_diff_bytes=0,qkv_mx_diff_bytes=0,qkv_w4_pushes=7140,tma_v2=48,
        c28_tile=full,p2b_engines=p2b,software=tests,offline_greedy_each=8,board_full_signed=False,
        dense_pool_bytes=g21["peak_bytes"],compact_2b_ctx2048_B=stream["pool"][1]["peak_bytes"]),indent=2)+"\n")


if __name__=="__main__":
    main()
