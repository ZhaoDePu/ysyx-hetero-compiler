# Phase 20A 双 HP 运行时

Phase 20A 的扩展版本为 `0x0c0c0200`，`CAP_FLAGS[7]` 为 `DUAL_HP1`。控制和计数寄存器在 `0x01b0–0x01bc`。Linux HAL 在控制 UIO 锁持有期间探测、切换和清理。选择双口前会检查基准 ABI、扩展版本和能力。未配置双口时，旧 HAL 和稀疏 KV 的 MMIO 路径保持原行为。

修改 `DUAL_HP_CTRL` 前检查 DMA、TC/VC、SC、TMA、双口分发器和 CMDQ 均已空闲。该偏移仅由 CPU 发起控制动作。读写计数按无符号 32 位相减，然后以每拍 32 B 折算。若超时，运行时报告未确认归零并避免向忙引擎写控制位。以 Linux 信号结束时，仅在信号处理器内记录停发请求，等待和 MMIO 写由会话执行路径执行。

`--exec-mode p20a-coalesced` 在 Qwen 的静态单行 CMDQ 中把同一 K 组内连续的 W4/W8 权重及 INT32 输出合并成最多 3,968 列的传输。NPU 维持原 496 列计算分片。相邻批次占用不同的 SRAM 半区，上一批结果存储和下一批预取分别与当前计算重叠。DDR 布局、KV、权重和定点归并保持相同。原 512 MiB 池和 512 KiB CMDQ 安全余量保持有效。`--exec-mode p20a-tma` 复用 2D 描述符和奇偶行切分。

YHB 的同名实验档仅在 CMDQ 录制时合并连续 DMA，要求计算引擎没有待交付结果，读写方向和标志相同，DDR 与 SRAM 两端连续并位于原半区。中间只允许出现 DMA 栅栏。该处理对 YHB1 文件格式透明。

## Phase 20B GPU v10 接口适配清单

- 只读定义 `CAP_FLAGS[8]` 为 `GPU_G11B_WARPCORE`。C19 的能力判断与 CMDQ 字段白名单维持既有执行语义。
- C20 独立验证 GPU kernel 入口与指令集，检查 SC 栅栏粒度和 TC/VC 双半区所有权。按冻结 ABI 提交 kernel 和 CMDQ 计划。
- 在模型计划中描述每项 D2H 格式、偏移、字节数和输出 buffer 所有权。保留 C18C 的 cbuf SYNC_FOR_CPU 与 UIO 路径，对齐真板 `YSYX_QWEN_PROFILE=1`。
- 以 C18C 42.86 MB/token 和实验 14.73 MB/token 为对照，逐项核对 INT32/Q16 舍入、溢出保护、全词表 logits、Top-1 与 KV。分别报 PL WALL、GPU 忙时、DDR/DMA 字节与 ARM 端到端时间。
