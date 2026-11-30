# Phase 22 VC 定点数值与调度合同 v1

适用模型为 Qwen2.5-0.5B-Instruct S3-H2/KV8、G64 A8、24 层。
数值合同以 C21B `f0e5780` 为黄金。硬件方可改变通道数、流水级、
计算顺序和 FIFO 深度，接口可见值必须与本合同逐字节一致。
目标 VC 频率 200 MHz，整芯片时序与吞吐需由 FPGA 的实现验收确认。

## 公共数字格式

- 所有传输多字节字均为 little-endian。Q16.16 为有符号 32-bit 整数。
  模型状态边界 `S = 2^26`。`clip(x) = min(S,max(-S,x))`，只在明确指定的输出点执行。
- `RHA(n,d) = sign(n) × floor((abs(n)+floor(d/2))/d)`，其中 `d>0`。
  意为最近整数、恰好半点向远离零舍入。硬件取绝对值前先扩位。
  除法实现可以用整数除法器或带精确余数校正的估商器。未经校正的倒数近似不能替代 RHA。
- G64 内每一组 64 个连续元素拥有独立尺度
  `a_scale=max(1,floor((max(abs(x))+63)/127))`，在 wire 上为 u32 UQ16.16。
  `A8[i]=min(127,max(-127,RHA(x[i],a_scale)))`，int8 二补码，禁止 −128。
  组之间独立舍入，最终下游 TC 消费的布局为连续 A8 与独立尺度数组
  （按组编号升序）。训练参数中的 Q24 exp ROM 和 Q16 RoPE ROM 均直接使用已冻结字节。

## 1. VC Stream Top-1（Op 14，语义 kind=2）

输入来自完成 bias 和饱和之后的 Op 14 输出流。每个向量恰有 151,936 个
`score:i32`。片号递增、使用全局零起点 ID，每片 1–256 有效列，
最后一片通常为 128 列。用 `valid && ready` 推进，每个被接受的有效
列恰好更新一次。遇下游背压时冻结当前输入标识与每个赢家。

初始化两路为空。每路比较键为 `(score, -unsigned_id)` 的字典序最大值。
unmasked 路接收全部 ID，masked 路仅跳过 151643/151645。
空状态可用 `id=UINT32_MAX, score=INT32_MIN` 表示，合法
`INT32_MIN` 分数也可当选。重置只在新向量开始前发生，跨分片和跨 CMDQ link
保留赢家。首列、绝对 ID、有效数需连续，缺片、重复片、越界返回错误，
禁止错误向量发布 token。最后一次有效输入被接收且全部分片结清后才允许输出。

| 输出 | wire 布局 |
|---|---|
| 生产 4 B | `selected_id:u32`。以本行采样的 `mask_stop` 位选择一路 |
| 可选调试 16 B | `id_all:u32, score_all:i32, id_masked:u32, score_masked:i32` |

生产 4 B 可经 ABI 专用结果寄存器返回。经 DMA 返回时，物理至少 32 B 对齐
并清零余量。调试开关关闭时无逐词表 logits D2H。
`kind=2` 是语义编号，新增能力位及 descriptor 寄存器分配由 FPGA 对接后确认。
P21A 已有 Group-Scale 和 Block-16 算术及其舍入保持原规格。

## 2. RMSNorm + G64 A8

输入 `x[896]` 为界内 Q16.16，`gamma[896]` 为 i32 Q16.16。
先计算 `sum=Σ_i int64(x[i])²`，使用 u64 累加。
`den=isqrt_floor(floor(sum/896)+4295)`。这里 4295 为固定 Q32 ε，
平方根整数地板；全零输入的 `den=65`。
再流式计算 `q16[i]=clip(RHA(int64(x[i])*gamma[i],den))`。
按 14 组分别执行 G64 A8。第一次统计期间可把 x 缓存在 SRAM，第二遍
广播同一 `den`，并在每组最大值确定后输出该组 A8/scale。
`sum` 小于 2^62，乘积绝对值不超过 2^57，可在 64-bit 通路内精确表示。

## 3. SwiGLU + G64 A8

`gate[4864], up[4864]` 接收 Block-16 或普通投影最终 Q16.16。
表 `exp-q24-le.bin` 是 4,097 个 u32 Q24 字，索引步进 1/256。
给定非负 Q16 幅度 `m`：

- `m >= 1048576` 时 `e=0`。
- 否则 `i=m>>8, f=m&255`，
  `e=(ROM[i]*(256-f)+ROM[i+1]*f+128)>>8`，用至少 33 bit 无符号插值。
- `p=(gate<0 ? e : 16777216)`。
  `silu=RHA(int64(gate)*p,16777216+e)`。
  `v=clip(RHA(int64(silu)*up,65536))`。其中两个 RHA 是两个独立舍入点。
- 组内 64 个 `v` 完成后输出 G64 A8+尺度，共 76 组。
  成对 SRAM 吞吐不足时可用一组流水交叠读写，数学次序固定。

ROM 以 `exp-q24.mem` 提供每行一字的 Verilog 十六进制输入。
C22-Prep 的原生 SiLU Q16 近似在这条路径中取消，保留冻结 Q24 插值及舍入。

## 4. RoPE、KV8 与分块精确 GQA

### RoPE 和 KV8

Q 有 14 头，K/V 各 2 头，每头 64 维。每个位置 `pos∈[0,2048)`
从 `rope-q16-le.bin` 读取 256 B。按 32 对 `(cos[i]:i32,sin[i]:i32)`
排列，每值 Q16.16。只旋转 Q、K，维度配对 `(i,i+32)`：
`out[i]=clip(RHA(c*u-s*v,65536))`，
`out[i+32]=clip(RHA(s*u+c*v,65536))`。先合并两个 64-bit 乘积，再舍入一次。

对旋转后的 K0/K1 和原 V0/V1 各执行一组 G64 A8。每组
`int8[64]+u32 scale` 是 68 B；每层每 token 依次存 K0、K1、V0、V1，
共 272 B。缓存以 layer-major、position-major 排列。
第 0–6 个 Q 头取 KV0，第 7–13 个 Q 头取 KV1。当前 token 写入后才允许同一
token 的 Attention 消费对应位置。KV8 解码为 `code × scale` 的精确 i32，
不额外饱和；它的绝对值可因量化略高于状态界。接入缓存应拒绝 −128
码和不在 `[1,528416]` 内的尺度。

### 480 token/批，两遍流式规约

每遍分片顺序相同，`valid=min(480,seq_len-first)`，只处理有效 token。
`seq_len=pos+1`，有效范围 1–2,048。先按一个 KV 头对应的 7 个 Q 头一组
处理，确保缓存与分数窗口可在同一 SRAM 半区内驻留。

1. 第一遍持有每 Q 头的最大值，初始化 `M=-S`。每 token 在 64 维内
   先求 `dot=Σ(Q16[d] * K8[d])`，后用该 token 的 K 尺度：
   `score=clip(RHA(dot * K_scale, 8*65536))`。累加、整体乘积与舍入
   用有符号 64 bit。每分片更新 `M=max(M, score...)`，分数写入持久 scratch。
2. 最后一批第一遍结束锁存 `M`。第二遍初始化 `den=0`、`mix[64]=0`。
   对每个分数计算 `w=EXP_Q24(M-score)`（EXP 插值同 SwiGLU）。
   `den+=w`，`mix[d]+=int64(w)*V_scale*V8[d]`。
   `den` 用至少 u36，`mix` 用 i64，跨批保留，不重缩放。
3. 最终 `out[d]=clip(RHA(mix[d],den))`，`den>0` 由全局最大值的
   EXP 权重保证。所需 O 投影输入由 14 组 G64 A8 派生。

全局最大值更新可以逐块在线执行。保留已定点的 `den/mix` 并在最大值变化时
用近似 EXP 重新缩放，无法对冻结 Q24 查表保持逐字节一致。因此生产合同
要求上述两遍，或用已证明对每个分数等价的实现。具体反例来自本包 ROM：
两个 128 LSB 的分差对应单步权重 16,744,512，Q24 乘积经舍入为 16,711,872，
而直接查 256 LSB 的正确权重为 16,711,808。两个 8.0 分差的乘法结果为 2，
直接查 16.0 按截止规则为 0。可存分数或重算分数；
两者共享相同 RHA、clip 和最终累加次序。`*.checkpoints.json` 给出每头
每块后的 pass1 最大值、pass2 分母及最终 i64 mix，用于定位差异。

### SRAM 与成对传输

每个 1 MiB 半区的 C21B 权重窗截至相对 `0xc8000`。提案沿用该界：
`[0xc8000,0xe7e00)` 为 480 × 272 B KV staging，
`[0xe8000,0xf6000)` 为 7 × 2,048 × 4 B 分数，
`[0xf6000,0xf8000)` 为稳定的 Q、累加器与参数。剩余地址留给后续调度。
RMS/Swi 可在该半区空闲后按生命周期复用，VC 与 TMA 对同一区域的访问需
共享槽或完成事件。需要预取时仅在另一半区持有同名独立位置。

DDR 中用相邻两位置组成 544 B 的 32 B 对齐传输组，层 stride
557,056 B。新位置写入支持 lane write mask 的 aligned burst，或用
PL 端 544 B 的读改写保留另一项；两种实现都需互斥拥有相应 pair。
读取尾部的未生效 peer 由 `valid` 严格排除。此合同选择 272 B 紧凑格式，
无需给每个 token 增加 16 B 对齐垫片。C21B 仍使用自己的 ARM 堆持有方式。

## 5. 512 MiB 保留池与 Link 拟议 ABI

Step 16D 模型镜像 516,950,656 B，包含原位重排的 191,758,336 B 子集。
旧工作环 10 MiB、瞬时队列 2 MiB 及 6,813,056 B 尾 arena 属于旧调度布局。
提案将非线性中间值留在 SRAM，DDR 中保留 2 MiB Eq/Perm、1 MiB 非常驻
workspace 和真正需要的 Link payload。`pool-layout.csv` 是字节级账本。
512 MiB 的 DMA aperture 与末尾 0.50 MiB guard 均保持。运行时必须在
一次会话开始前明确选择 C21B 或 P22 布局；模式变更先排空事务再重建布局。
旧 C21B 大工作环和 P22 24 层 KV arena 不同时常驻。

旧 320,978 条作为预算锚点，按 `262,144 + 58,834` 条拆分，64 B
对齐、每命令 8 B，样例 Link 头是 `cmdq-link-headers.bin`。
这组数验证容量和 next-link 地址。实际解码程序必须重生成，以便合并
旧批次中间 END 并加入 VC/TMA 依赖。实际 word count 在发版时重新检验，
超过池预算则拒绝开工。

| Link 头偏移 B | 类型 | 含义 |
|---:|---|---|
| 0 | 4 byte | `P22L` |
| 4 | u16 | version=1 |
| 6 | u16 | header_bytes=64 |
| 8 | u32 | flags，bit 0 LAST，其他必须为零 |
| 12 | u32 | descriptor_count，1–262,144 |
| 16 | u64 | 已登记命令 arena 内的绝对 DMA 地址，64 B 对齐 |
| 24 | u64 | 下一头的绝对 DMA 地址，64 B 对齐，LAST 时为 0 |
| 32 | u32 | 从 0 逐段递增的 sequence |
| 36 | 24 B | 保留清零 |
| 60 | u32 | 前 60 字节的 CRC-32C，反射多项式 0x82F63B78，初值和 xorout 均全 1 |

START 前登记头 arena 与 payload extent，发布前完成相应 cache sync。
链预检限制 16 段，拒绝循环、坏 CRC、版本、保留位、地址溢出、环境越界、
重叠区间及无法访问的地址。命令 opcode、配置信号与 DMA 还需逐条通过
现有 whitelist 和范围校验。不能只验证 Link 头。会话期间链接表与静态命令
保持不可变，动态输入在独立参数页更新。

中间段计数耗尽后接续下一头，保留配置、引擎所有权与 8-Slot 状态。
中间段不放 END；仅 LAST 段以 END 收尾并排空，全部完成后完成寄存器只发布一次。
故障锁存首个错误、sequence 和 word ordinal，停止新命令并安全排空。
失效结果不得发布，KV 当前记录用同一 `pos` 完整重发，已提交历史保留不变。
建议扩展独立 CAP 位和 link-base/region 寄存器。旧固件继续使用原有
CMDQ_BASE/MAX_COUNT 路由，不能把 P22 Link 当普通命令流发送。

## 6. HP0 + HP1 + HP3 连续 Burst

TMA/权重描述符携带 per-request 端口选择（物理 0、1、3）及完成标签
`[layer,tile,half,epoch,part]`。可由编译器按端口实测吞吐设置权重。
规划器按连续字节划分不跨 4 KiB 页的 stripe，每个 stripe 整体分配给累计
目标进度落后最多的端口，候选 `1:1:1` 或 `4:4:3`。
页内再按端口数据宽度、AXI 长度以及 SRAM 半区边界形成实际 burst。
DMA 的绝对物理地址区间、burst 尾值和目的 SRAM 必须预检。

保留同一 weight tile 的原始 byte offset，三个端口写入互不重叠的
同半区子区间，TC 仅在全部标签返回后可读。跨半区权重乒乓执行时，
另一个半区可进入专属 VC/TMA 阶段。同一 AXI ID 和同一 SRAM 目的区
不得因路由改变而产生读后写重排序。建议提供每端口独立 outstanding credits、
读写字节、busy、并发和首个错误计数。样例字节分配是规划校验，
Phase 22 真吞吐需要三端口并发实测。
