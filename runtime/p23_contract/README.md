# Phase 23 Qwen2.5-1.5B 软件数学与 DMA 合同

本合同以冻结 Phase 22B 数值实现为基准，扩展模型几何与地址域。旧 CAP 仍使用现有窗口与寄存器语义。Phase 23 的高端物理地址、分块锁与三口搬运需后续 RTL 验收。

## 定点与 Op 15

- Q16 是小端 s32，饱和区间含 ±2^26。取最近整数，半数远离零。对正除数 d，先用 (abs(x)+floor(d/2))/d 再恢复符号。
- Op 14 Group-Scale 逐 G64 组计算 INT32 点积，乘 UQ24 权重尺度和 UQ16 激活尺度，除以 2^24 并舍入。分组项加到 s64。若有 Q16 bias，只在最后一窗加一次再饱和。K=8960 有 140 组，分为 128+12。第一窗保留 s64 累积状态，末窗写 Q16。Fold4/Fold8 仍分别生成各 G64 点积，保留独立尺度和舍入。先合并原始点积会改变数学结果。128 组续窗与偏移语义需要能力门卫。
- RMSNorm 接受 896、1536、2048。以 u64 加平方，取 mean=floor(sum(x_i*x_i)/width)，root=isqrt(mean+4295)，每元素输出 clip(round_away(x_i*gamma_i/root))。随后各 64 个元素以峰值求 scale=max(1,floor((peak+63)/127))，将 round_away(x/scale) 饱和至 [-127,127]。求根和最大值均用整数。EPS 是 Q32 4295。
- SwiGLU 用冻结 4097 项 UQ24 ROM。输入绝对值达到 16*65536 时 EXP 返回零。其余按 Q16 单位 d 分解为 i=d>>8 和 frac=d&255，插值 ((256-frac)*lut[i]+frac*lut[i+1]+128)>>8。置 e=exp_neg(abs(gate))，silu=round_away(gate*(e if gate<0 else 2^24)/(2^24+e))，再输出 clip(round_away(silu*up/2^16))。8960 拆成 4480+4480，每半边 70 个完整 G64 组，软件与整宽逐位相同。两段 A8 分别写 4480 B。各段 UQ16 尺度有效 280 B，以 288 B 的 32 B 对齐独立写回，逻辑拼接去掉两段填充。
- RoPE 每头把前后各 64 个坐标配对。位置系数按 i=0..63 存 Q16 cos(pos/1e6^(i/64)) 与 sin，共 512 B。分量执行复数乘法、除以 2^16、舍入及饱和。只旋转 Q、K。
- KV8 记录按 K0、K1、V0、V1 排列。每头 128 个 int8 后接小端 u32 UQ16 动态尺度，单头 132 B，单 token 528 B。层基址 4 KiB 对齐，token 紧密排列。写回以相邻两个 token 为一个 1056 B 事务，支持读、改一条、整对回写。若另加字节写选通，掩码须只覆盖目标记录。写回完成后发布 token valid，保留邻接有效 token。
- GQA 给每个 Q 头选 floor(q_head/6)。score=clip(round_away(dot(Q16,K8)*k_scale/741455))，其中 741455=round(sqrt(128)*65536)。480 token 一块，第一遍扫全局最大，第二遍以同一最大值对 ROM 计算权重。输出 clip(round_away(sum(weight*v_scale*v8)/sum(weight)))。混合和用有符号 64 位，先乘加再统一除法。32、480、481、2048 由独立 Python 稠密参考与 C99 分块路径对拍。旧 0.5B 保留 64 维及其 524288 除数。

## SRAM、链式 CMDQ 与高端 DDR

最大的 W4 Down tile 用 128 列，权重 573440 B，部分和及尺度各 71680 B。K=1536 的 Gate/Up/Head 用 256 列，W8 Head 权重 tile 393216 B。480×528 的 KV tile 为 253440 B，复用该半区结束投影后释放的权重窗口。双半区映射、DDR 分配、命令预算及吞吐数据由规划器生成。

高端池为 [0x8_0000_0000,0x8_6000_0000)。需要能力位与高端基址寄存器，CMDQ 和各 TMA/AXI 路径须同时覆盖完整地址位宽。可在新模式让 32 位 LINK 地址字段表示池内字节偏移，经 64 位范围检查后加基址。现有 v13 的 32 位 LINK 绝对地址和 512 MiB 池无法直接部署 1.5B。目标要求 8 B 对齐、同一 arena、段计数不超过 262144、无回链。末段 END，其余段末指令为 LINK。地址、命令实现以及半区并行互锁仍待 RTL 签核。

吞吐模型按 200 MHz、每口 128 bit。理论值取完全重叠下搬运与 TC 加 VC 两条路径的较慢者。工程区间取 80%–94% 搬运效率、较短路径的 15%–35% 暴露，加 6–15 ms 固定控制开销。TC/VC 基数来自归档 C22B v13，按单平面 MAC 比与长上下文 VC 斜率外推。折叠倍率只作用于 TC。

## 软件重放

交付目录带相邻的 p22_vc.c/h。在仓库中可从 ../p22_contract 引用。二进制为小端。

    python3 vectors.py vectors --check
    cc -std=c99 -O2 -Wall -Wextra -Werror -I. check.c p22_vc.c -o p23-check
    ./p23-check vectors
