# C30 Gen2.1 NPC 结果邮箱

此用例覆盖真实 NPC 在作业活跃期消费 TC `out_s32` 的 row 0、lane 0。NPC 本地邮箱地址为 `0x10000088…0x1000009c`。TC 写完对齐的 s32 SRAM 行以后，邮箱提供带 epoch 和 sequence 的首个 s32 标量。固件读取稳定标签和数据，确认当前 epoch 内 sequence 从 1 连续增加，依次写 `ACK_EPOCH` 和 `ACK_SEQ`。ACK 由 NPC 完成，PS 加载器通过 DDR 读回和 IRQ 核对执行结果。

固件沿用 64 B NPC 记录及 TCM `1024` B 表头。表头字 2 缺省为 0，队列 3 的作业在 descriptor bit 160 为 1 时逐条消费邮箱。表头字 2 bit 0 支持显式 kind 3 批量消费，其中记录字 0 为条数，字 1 为测试忙等次数。等待 TC 退休或 fence 前须消费相关邮箱结果。测试专用 bit 1 启动三种无效 ACK 注入，bit 2 开启 kind 4，后者按收到的标量选择固件内两个预编译记录尾部之一。

| 冻结 Tile | epoch 2 WALL | epoch 3 WALL | epoch 4 WALL | 正确 ACK | 无效 ACK 拒绝 | 旧 epoch 丢弃 | SRAM 对拍 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A13 `latest` | 2,363 | 3,335 | 15,918 | 7 | 21 | 1 | 896 B |
| P2C-R2 `388faab17b6ff02cc79acf944fd26d6e666dedc8` | 2,299 | 3,239 | 15,918 | 7 | 21 | 1 | 896 B |

epoch 2 和 3 复用同一固件，只更新激活 SRAM 数据，真实 TC 标量从 1,572,864 变成 3,145,728。NPC 因此选择 1 条或 2 条尾作业。三个 epoch 之间均无硬复位。epoch 3 在 TC 前从测试台注入一条上一 epoch 的 producer 事务，当前邮箱丢弃且随后的真实序号从 1 开始。epoch 4 刻意延迟邮箱读取并验证第二条真实 TC 产生反压，A13 为 14,249 拍，P2C-R2 为 14,282 拍。

`mailbox-local` 是第 6 级独立可加载子用例。冻结 P2C Tile 仿真通过真实 LD0 → TC → NPC 邮箱 → TMA-ST，验证 32,768 B 完整 DDR 结束态。LD 16,448 B，ST 128 B，最后一笔 AXI B 延迟 64 拍，IRQ 在 B 后到达。P2C WALL 2,154 拍，A13 WALL 2,186 拍。记录仅覆盖 TC 标量驱动的 NPC 动态控制和板端加载 ABI。Qwen 词表 Top-1 的 DDR 四窗路径和全模型连续生成须以其各自回放作验收。

`mailbox_replay.sh` 接收只读冻结输入和独立输出目录。A13 校验交付清单，P2C-R2 校验 staged Tile 及四个固定 FPGA 适配源。两次 `vvp` 分别执行活跃期/epoch/反压用例和板端格式 DMA 用例。RV32E 代码经既有 TCM 构建器指令集审计，564 B、141 条指令。运行只使用 Icarus 和宿主交叉汇编器。
