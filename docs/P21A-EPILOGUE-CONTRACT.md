# P21A Qwen 片上 Epilogue 数学契约 v1

适用模型为 Qwen2.5-0.5B-Instruct S3-H2、KV8、逐 token 逐组 A8。模型 SHA-256 为
fb6bc64c1e831bae530e19b15937e8475b8fe506ea8dab0372345065f98ed787。
基线代码为 C20 5c5e2b7260097795f192ba7945e04fe8ab279d1c 的
runtime/c11_qwen_ref.c 与 runtime/c11b_qwen_z15.c。数学、张量和黄金文件的规则在本版冻结。寄存器地址及描述符为 FPGA/编译器联调提案。

## 形状、类型和坐标

| 投影 | K | N | G64 组数 | 权重 | Epilogue | bias |
|---|---:|---:|---:|---|---|---|
| Q | 896 | 896 | 14 | INT8 | Group-Scale | Q16 |
| K | 896 | 128 | 14 | INT8 | Group-Scale | Q16 |
| V | 896 | 128 | 14 | INT8 | Group-Scale | Q16 |
| O | 896 | 896 | 14 | INT8 | Group-Scale | 0 |
| Gate、Up 各自 | 896 | 4,864 | 14 | INT4 | Group-Scale 或 Block-16 双平面 | 0 |
| Down | 4,864 | 896 | 76 | INT8 | Group-Scale | 0 |
| Tied LM Head | 896 | 151,936 | 14 | INT8 | Group-Scale + 可选双路 Top-1 | 0 |

权重格式和每层 Gate/Up 路由取模型元数据，以 d2h-by-tensor.csv 为准。S3-H2 有两层 Gate/Up 使用普通单平面，其余 22 层使用双平面 Block-16。普通 INT8 权重为有符号二补码。INT4 低半字节为偶数 K 元素，高半字节为奇数 K 元素，符号扩展后范围 [−8,7]。每段点积使用同一个 token 的 64 个有符号 A8，范围 [−127,127]，无零点。A8 的正整数 Q16 尺度 A[g] 以 U32 装载，最大值 528,416。TC 输出二补码 S32 部分和 D[p,g,c]，INT8 权重段绝对值 ≤1,040,384，INT4 ≤65,024。本文的 K/V 投影输出在 RoPE 与 KV 写入前。bias、输出、logits 都为 S32LE Q16，数值是整数除以 65,536。**输出钳位 −67,108,864 到 +67,108,864，含端点。** 主路径使用整数全程，没有 FP32、BF16 或 INT16 转换。

列 c 表示 tile 内物理输出通道。标准 tile 包含最多 128 列，尾部取实际宽度。所有数组下标从 0 起。Prefill 的每个 token 有独立的 A、累加器和 Rank 状态，可重用驻留权重尺度和元数据。v1 描述符服务 1 token，16-token 批量发令由编译器展开，每 token 单独计行间放置与完整对账。下表中的字节数均为十进制，MiB 表示 2^20 B。

## Group-Scale

普通张量 w24 是 U32 Q24。可以为零。尺度布局为 [g][全局输出通道]，每组占 4×N B。tile 输入把尺度和点积变为各自紧致的 [g][tile_col]。若输出有 bias，从逻辑输出坐标取 S32 Q16 bias。

1. 令 P=D[0,g,c]×W24[g,c]×A16[g]。P 保留全精度及符号，有效幅度至 71 位。推荐 TC×尺度乘法路径至少支持 **有符号 72 位** 中间结果。也可先令 U=abs(D)×W24，再对 U 做 Q24 商余拆分，并计算 (U>>24)×A16 + (((U & 0xFFFFFF)×A16+0x800000)>>24)，最后恢复 D 的符号。
2. 每组单独算 T[g,c] = sign(P)×floor((abs(P)+2^23)/2^24)。正负半整数向远离零舍入，非 RNE。floor 仅施加于这里的非负数。
3. 对同列按 g 递增累加 T，在全部组完成后加 bias，再做一次 Q16 钳位。每项、每组、分块和上均不允许提前钳位、截断或回绕。全范围的和含偏置幅度 ≤10,696,046,159,724,544，建议使用 S64，最低需 S55。
4. 输出 [c] 为逻辑列排列。禁止先对全部未舍入乘积求和再舍入。

## Block-16

W24 为 **每组每个 16 列物理 panel 一个 U32 Q24**，范围 [1,2^26]，模型布局 [g][panel]。同一 panel 的 coarse 与 fine plane 共享 W24。权重存储为 [plane][panel][g][lane][K nibble]。逻辑排列 LUT Perm 由物理列指向逻辑列，U32，无重复且小于 N。Eq 是物理列独立的 U32 Q16，范围 [1,2^20]。H2 常规两平面，测试也接受同规范单 coarse plane。没有 bias。

- 对 panel 求 H[g]=W24[g,panel]×A16[g]，U46 精确乘积。e=ceil(log2(max(1,max_g H[g])))，e 为 0–46。最大值为 2^x 时取 x。U=2^e，不能用 (1<<e) 的 32 位结果。
- C[g,0]=RNE(H[g]×256/U)，C[g,1]=RNE(H[g]×16/U)。系数可用 U16 携带。coarse 范围 0–256，**256 必须精确保留**，需 9 位。fine 范围 0–16，不能先舍入 coarse 再除以 16。计算系数的移位中间量使用 U54 或更宽。
- 每列、每组、每平面单独求 T[g,p,c]=RNE(D[p,g,c]×C[g,p]/256)，再按组号增加、同组 coarse 在 fine 前，精确累加到 S32。推荐 S32 乘法和累加。中间和绝对值 ≤1,820,672。点积载荷顺序仍是 [plane][g][c]，与累加顺序是两个独立约定。
- 最终 F=RNE(Ac[c]×Eq[c]×2^e/2^40)。e≤40 时直接在 S64 乘积上做 40−e 位 RNE。e>40 时做精确左移 e−40。全部计算可用 S64，此分支幅度 ≤122,183,229,636,608。钳位后写到逻辑列 Perm[c]。
- RNE 对分子取绝对值，q=floor(mag/divisor)，r=mag mod divisor。2r>divisor 或 2r==divisor 且 q 为奇数时加一，恢复原符号。最后一步前无截断。用符号右移近似实现时必须覆盖负半整数、反号和 e=0 场景。

Gate 和 Up 都按各自 Perm 散写。若只分配 tile 暂存，需把最终值与逻辑列配对后散写到同一半区的完整 4,864×4 B 缓冲，再发一次逻辑连续 STORE。不同 tile 可平行生成，任何一次 DMA 导出须等待本矩阵所有散写完成。全矩阵置换是编译器加载模型时的检查项。

## LM Head 门禁

对已钳位 Q16 在片内生成两个最大值。比较时以有符号 Q16 大者优先，同值取更小的全局 token ID。一条包含所有 token，一条屏蔽 151643 和 151645。跨 tile 比较规则相同。建议使用 32 B 对齐输出，前四个 U32LE word 为 [id_all, score_all 的 S32 位模式, id_masked, score_masked 的 S32 位模式]，后四个 word 保留置零。内部空集合用 ID=0xFFFFFFFF、score=0。完整 151,936 词表的正式输出两条都有效。按 C19 软件的 min-new-tokens 逻辑选择使用哪条。调试可额外导出完整 607,744 B 逻辑顺序 logits。跨 token 必须重置 Top-1。单 tile 或中途值禁止发送到 PS 作为最终采样值。

## 片上地址与事务提案

以下为每个 1 MiB 半区内的偏移。Half-1 在每个相对偏移上加 0x100000。全部地址以字节为单位。

| 半开区间 | 工作集 |
|---|---|
| [0x00000,0x02000) | 输入 A8，可容纳 K=4,864 的一行 |
| [0x02000,0x42000) | TC 权重窗口，最多 32 个 G64 × 128 个 INT8 列，每段独立消费和覆盖 |
| [0x42000,0x4C000) | D[p,g,c]，普通上限 38,912 B，Block-16 上限 14,336 B |
| [0x4C000,0x56000) | W24，普通上限 38,912 B，Block-16 上限 448 B |
| [0x56000,0x57000) | A16、Bias 或 Eq/Perm、累加器、版本 1 描述符及该 tile 的本地控制 |
| [0x57000,0x5C000) | 最终逻辑 Q16 输出和 32 B Rank，可容纳 19,456 B Gate 或 Up |
| [0x5C000,0x100000) | 预留给后续调度和各引擎工作区 |

两个半区合计 2 MiB。A/B/D/元数据/输出各自范围单独验证。块级地址保持 32 B 对齐，候选描述符基址 64 B 对齐。32 B 对齐后的长度也必须留在原半区。真实 payload 不含 DMA 尾填充，填充写零。调度器独占输出区至最后一个写者完成。CMDQ 用既有 READY/PHASE 共享槽表达 TC→Epilogue→STORE 三段依赖，消费完成令牌后才回收半区。失败需停止后续 STORE 与成功 signal，并用既有队列清理步骤回收本会话持有槽。Head 的 32 B 累积 Rank 固定在同一拥有半区，v1 不跨半区共享 Rank。

建议探测 0x0124 CAP_FLAGS[9] 与 EP_VERSION 双条件，旧壳不访问新窗。0x0200 EP_VERSION 只读 0x00010000，0x0204 EP_DESC_SRAM 写局部 21 位地址，0x0208 EP_CTRL W1P bit0 START、bit1 CLEAR，单次仅写一个位。0x020C EP_STATUS 只读 bit0 BUSY、bit1 DONE、bit2 ERROR。0x0210 EP_ERROR 稳定错误码 0 成功、1 版本/保留位、2 形状/范围/对齐、3 不合法的重入/Rank 顺序。旧 CMDQ 采用 WRITE 和有界等待或共享槽消费。建议验证结束后再批准新寄存器白名单，CAP 位现阶段不在 C20B 写入或模拟为真实硬件。

64 B 描述符按 16 个 U32LE 排列。地址字段均为芯片 SRAM 的 21 位字节地址，未使用字段填零。建议使用如下布局。

| Word | 说明 |
|---:|---|
| 0 | 0x31415045，字节 EPA1 |
| 1 | bit0 Block-16、bit1 双平面、bit2 W4、bit3 有 bias、bit4 Head Rank、bit5 Rank 初始化、bit6 Rank 末块、bit7 同时保留调试输出，其余为零 |
| 2 | [7:0] groups、[23:8] tile 列数，其余为零 |
| 3 | 全局首物理列 |
| 4 | 矩阵总输出列 N |
| 5–8 | D / W24 / A16 / Bias 基址 |
| 9–10 | Eq / Perm 基址 |
| 11–12 | 逻辑输出基址 / 32 B Rank 基址 |
| 13–15 | 保留，零 |

Rank 只适用于普通 Head 模式。Rank 首块必须 W3=0 并设置初始化，后续块 W3 连续递增，末块必须 W3+tile 列数=N 并设置末块。每块的矩阵形状、Rank 地址一致。Rank 的输出区可在调试关闭时省去 W11，其余普通 tile 的连续输出地址由编译器放到 W11。Block-16 W11 指向完整逻辑输出，GEMM/D2H 字节仍按各张量实际长度核算。若 FPGA 端已有同一地址的分配，以双方评审后的版本号和映射为准。

## 黄金文件

输入 .job 的前 8 B 为 ASCII P21AVEC1。其后是 8 个 U32LE，依次为 kind、width、groups、planes、weight_bits、first、N、reserved_zero。kind=0 普通、1 Block-16、2 Top-1。测试格式是紧致文件，和 64 B 事务提案不同。

- kind=0/1 数据顺序为 D[plane][g][c] (S32)、A16[g] (U32)、W24[g][c 或 panel] (U32)。kind=0 接 S32 bias[width]，可全零。kind=1 接 U32 Eq[width] 和 U32 Perm[width]。
- kind=0 的 .gold 是逻辑连续 S32LE。kind=1 的 .gold 是按输入物理 tile 的遍历顺序列出最终经过钳位的值，每项的真实输出位置在 job 的 Perm[c] 中。RTL runner 可在全局逻辑散写后按 Perm 顺序取样。给定模型验证 Perm 唯一性。
- kind=2 的 groups、planes、weight_bits 填 0，输入只有 width 个 Q16 logits，以 first 为 token ID 基址。.gold 是 32 B Rank。覆盖负分、同分、停止屏蔽和空的屏蔽集合。
- 真实样本基于 S3-H2 token 151644 与 56097 在模型中顺序执行。覆盖 L0、L12、L23 的 Q/K/V/O/Gate/Up/Down 及词表首、中、末 tile。真实 .gold 由未改动的 C19 普通与 Block-16 CPU 路径独立计算。随机向量用固定种子 0x21A。Python 校对器全整数独立实现，C99 校对器调用后端整数算子。

在包目录可执行下列检查。

    sha256sum -c SHA256SUMS.txt
    python3 verify_vectors.py vectors
    cc -std=c99 -O2 -Wall -Wextra -Werror check_vector.c -o check_vector
    python3 verify_vectors.py vectors --c-checker ./check_vector
