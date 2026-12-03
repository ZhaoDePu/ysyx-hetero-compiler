# C29 TMA 合包与回放

## 生成格式

按输出 32 列分片优先、K 组次序展开。一个 job 在块内占连续的三条配置线和 B0/B1 原生面板。配置线 0 存两个 lane 的打包零点，线 1 存两个 lane 的权重尺度，线 2 保留给 live activation scale。源 vpack 的压缩编码不变。输出 4 KiB 对齐的 32 KiB 或 64 KiB 超块，末尾用零填充。整块放进同一个 bank，交替调度到 LD0/Base 0x080000 和 LD1/Base 0x100000。复用必须在上一轮同 bank 消费者退休之后。Activation scale 写入只能发生在软件拥有的缓冲中，`bind_activation_scales` 按实际 K 组复制并保持其余位置不变。

每个 DeltaNet 层有 2,048 条 512 B 行。16/32 KiB 批次分别载 32/64 行。读已提交页，算子对 SRAM 批次产生 shadow，向尚未发布的 DDR 页发 ST。ST 退休依赖最终 AXI B。32 KiB 方案整模型每方向 576 条传输命令，字节数保持 18,874,368。两个状态槽从 bank base + 0x10000 开始，与上述两份 64 KiB 权重槽不重叠。

2B 的 64 KiB native 全模型计划会超过 1.35 GiB，`ld-ledger.csv` 的 `native_weight_ddr_bytes` 是重复稳态读取的物理载荷总量。2B 软件只需保留一份紧凑 vpack，以本工具按块重排到 staging buffer，无需在 DDR 建立全量第二份 native 镜像。本工具输出布局、模板与验证样本，未测整模型逐步装载的 host 开销。

## 可复现入口

```sh
python3 -B -m tools.c29.tma_blocks emit C26.vpack C26.json OUT_QKV --kib 64
python3 -B -m tools.c29.tma_blocks verify C26.vpack C26.json OUT_QKV
python3 -B -m tools.c29.tma_blocks ledger C26_MODELS C28/checkup-v0.json OUT_LOGS
bash tools/c29/tma_replay.sh WAVE4 WAVE4D C27_VECTORS OUT_QKV NEW_SCRATCH OUT_LOGS
```

冻结独立端口的 32/64 KiB GB/s 测试使用真实 QKV 超块原生字节。写基准只是用相同字节作数据刺激。P2B 的 HP0/HP1 双读与 HP3 单写有不同的物理/预算上限，体检单须使用对应带宽。带 credit-gap 的单测只是敏感性模型。

`tools.c29.tma_smoke` 用严格 C99 oracle 和冻结 Wave4 整 Tile 证明三块完整的 DDR→SRAM bank ping-pong、同 bank 复用等待、三个真实权重 M1 TC 单组载荷的输出和最终 B/IRQ。它使用固定 A8 输入及均一尺度，覆盖数据路径与重用时序。全投影 SC 归约由独立记录验证。
