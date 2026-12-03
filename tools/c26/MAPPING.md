# C26 Qwen3.5 到 Gen2 latest 的映射

适用 0.8B 和 2B 文本路径。以下 SRAM 地址、依赖和页大小是 C26 编排草案。冻结 RTL 对拍覆盖真实分片和候选 Tile，尚未执行完整地址表的 24 层 RTL 作业。

| 计算 | 位置 | 编排 |
|---|---|---|
| 共享词表 embedding / LM Head | TMA、TC、VC、NPC | 词表 248,320。embedding 只取一行，词表头分四个不超过 65,536 行的 ID 窗口。选同时保存 score 与局部 ID，加入全局偏移后比较，同分取较小 ID。真板后端仍需实现跨窗口收尾 |
| 各输入、输出与 FFN 投影 | 双 TC | G64 W4−zp 或 G32 MXFP4，wire 2/3。F2 每拍 8 K，M≤5 时不超过 16 物理行。不得将配对面板跨越尺度组。N 每对 TC 覆盖 32 输出，Q16 参考指数 −2 |
| DeltaNet causal Conv | VC q35_conv_silu | 对每 16 通道加载最近 3 个已提交输入与当前输入、4 组逐通道系数，分别 MUL/MAC，然后 SiLU。状态历史跟随接受位置提交 |
| DeltaNet L2、α、β | VC L2 与 q35_alpha_beta | 对每 128 维用 8 段规约。Q 附乘 1/√128。静态 −exp(A_log) 离线表，动态计算 exp(−exp(A_log)·softplus(a+dt_bias))，β 走 sigmoid |
| DeltaNet recurrent / gated norm | VC DN、FLUSH、RMS、q35_mul | CPU 参考为 [head,k,v]。硬件每个 [head,v] 按 128 元素连续 k 行装载与写回。先读主状态，VC 输出 dot(S,q)。RMS 后乘 SiLU(z) 和实际逐通道 γ |
| Full-Attn Q/K 归一化、RoPE | VC | Q 投影每头拆成 256 数据和 256 gate。Q/K RMS 按头。前 64 维旋转，其余旁路。text-only 三个 M-RoPE 位置相等，生成 32 个相位对 |
| Full-Attn KV8、QK、PV、输出门 | TMA、TC、VC | 两个 KV 头，每组 4 个 Q 头。KV 每层紧凑为 1,040 B，64 B 行 TMA 用 1,088 B。大上下文按最大 240 token DMA 分段。TC QK 分片后应用 KV8 尺度。VC 在线 max/sum 与高精度 PV，最后乘 sigmoid(q_gate) |
| SwiGLU | TC、VC | Gate/Up 并列 TC，VC SiLU(gate)×up。Down 消费 VC 动态 A8 结果，注意上一波缓冲仍被 VC/TC 读取时不得复用 |
| 原生 MTP | TC、VC、NPC | 目标隐藏态和下一个 token embedding 各做 RMS，再拼接进入真实披露的 FC。单层 Full Attn 和输出 RMS。每一草稿步重新经过共享 LM Head。草稿 KV 独立于目标 6 层 KV。硬件验证工作集还需支持部分提交和跨页 top-1 |

## 双缓冲工作区草案

单位为字节区间，右端开区间，64 B 对齐。Bank Group 由 local[20:19] 决定。

| 组 | 范围 | 用途 |
|---|---|---|
| 0 | 0x000000–0x004000 | 既有 NPC TCM |
| 0 | 0x004000–0x020000 | 残差、活动 token、动态参数 |
| 0 | 0x020000–0x034000 | 当前层 conv 行驻留，6,144×3×4 B |
| 0 | 0x034000–0x038000 | VC DN 行及 5 步 Q/K/门控 |
| 1 | 0x080000–0x0C0000 | 权重缓冲 0 |
| 1 | 0x0C0000–0x0C8000 | A 面板/尺度/零点 0 |
| 1 | 0x0C8000–0x0E0000 | TC 输出和短至 256 行的部分和 0 |
| 2 | 0x100000–0x140000 | 权重缓冲 1 |
| 2 | 0x140000–0x148000 | A 面板/尺度/零点 1 |
| 2 | 0x148000–0x160000 | TC 输出和部分和 1 |
| 3 | 0x180000–0x1C0000 | KV8 暂存 240×1,088 B，占 261,120 B |
| 3 | 0x1C0000–0x1E0000 | VC 分块归约与门控 |
| 3 | 0x1E0000–0x200000 | SC/SRAM 侧口和词表 ID 合并输出 |

## 票号、原子回滚和限制

NPC 以 256-bit VQ 记录放置 TMA、TC、VC 和可选 SC 作业。双缓冲每次复用等待前一消费者票号。TC wait 同时依赖 A/尺度和面板 TMA 票号，VC wait 依赖 TC 退休。对 DN 不可原地覆盖主状态，写影子页，TMA-ST 收到最后 B 响应后才推进可见尾指针。拒绝时丢弃影子页，按接受的输入前缀从主状态重放。目标的 conv 历史和 Full-Attn KV 尾指针同一事务发布。影子状态只需一份 20,201,472 B，主副本共 40,402,944 B。草稿 KV 需要按已验证目标隐藏态重建尾段。

最新候选的 AXI 单拍 32 ID 性能与 10–12 GB/s 板上目标不能等同。模型只用后者作为参数。TOPK 的 16-bit 局部 ID、TC 物理组和 VC 解释器调度开销都是整 Tile 集成检查点。本节未新增 RTL 或 SC 指令。
