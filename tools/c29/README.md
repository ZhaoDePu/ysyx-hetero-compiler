# C29 P2B 候选套件与 Gen2.1 合同

C29 继承 C28 和 Gen1 v12 的受保护资产。所有回放使用固定的冻结输入。C29 目录同时提供量化数据格式、调度产物、软件黄金和已与冻结硬件对拍的代表性子程序。

## 证据入口

- `REPORT-C29.md` / `checkup-v1.json` 总结实拍、读写物理预算、整模型外推和当前硬件验收边界。
- `npc/` 含基线、32 指令通用 PUSH、零 TCM data load 热模板，以及 6 次整 Tile 真实投影块回放。
- `tma/` 含 v2 乱序 48/48、400 ns 32/64 KiB 快照、DN 批写与权重合包、冻结三块真实 TC 乒乓。
- `sc/` 含 W4/MXFP4 完整 L0 QKV 的真实逐组黄金、TC/SC 测量和 7,140/13,327 次计划描述符。两个阶段用同一份字节向量串接，整投影共享 Tile 墙钟尚未签核。
- `ps/` 是 Qwen3.5-0.8B W4+zp 和 INT8/G128 两条在线 CPU 黄金轨迹，附每一步可二进制重放的四窗候选。两组各验证 8 个在线生成 token、DN/conv/KV 状态、真实 MTP 接受/拒绝及失败隔离。
- `stream/` 提供真实 2B L0 QKV B0/B1 输入/输出、两步完整 CPU 流式黄金、1.35 GiB 池账本和展开基准。
- `gen21/` 含保留位全零兼容的描述符、s48/s32/密排/读信用及 epoch 邮箱合同，2,057 份 ScaleMAC 金标。
- `MODELS.sha256` 定位远端实际数据镜像。Windows 套件只同步轻量代码和黄金，GB 级镜像保留在归档内。

## P2B 主机接力接口

`bin/ps_p2b.aarch64` 和 `bin/ps_p2b.x86_64` 是 M=1 主机接力装载器。`--version` 只显示编译出的 ABI。在冻结 P2B 上 TCM 是独立 BRAM，主 SRAM 内同地址的 DMA/VC 写入不影响 NPC。主机先读取 ABI 和状态，作业只从空闲期写入 patch，再 START。匹配的 IRQ 在最后 B 退休后给出；随后按实际 VC TOPK 格式从 DDR 读四个 64 B 行。PS 在下一轮使用四窗全局胜者，同分取最小 ID，NaN 及硬件空候选被略过。空候选 `[-Inf,0xffff]` 与某个真实的 -Inf/65535 同编码，当前输出域是有限 Q16 转 FP32，因此不会歧义。主机按失败闭合，前一份 DN/conv 页及 KV 尾在失败后继续可见。

固定 patch ABI 在 128 B 运行头内。完整程序镜像须在 TCM 0x45C 声明 little-endian `CPS1` 标记，0x460–0x47C 依次为输入 token、已接受长度、KV 尾、draft KV 尾、主 DN/conv 页、预期 epoch、DDR 候选行帧偏移，每字段一字。启动前由板组提供安全的 MMIO 和预留非缓存 DDR 映射。程序不会选择普通系统 RAM，权重由外部装载步骤写入已保留池。当前完整模型的跨 K、非线性和多次 START 合成调度尚未签核，套件没有伪造或重命名为 CPS1 的可执行模型固件。硬件执行入口需配合后续编译镜像，CPU 黄金和代表片段可以立即验证。

离线复核四窗合并和同一真实密排窗口的本机展开。以下命令不访问设备。

```sh
bin/ps_merge.x86_64 ps/W4zp/top1-01.bin
bin/stream_bench.x86_64 stream/real-qkv-dense-b0b1.bin stream/real-qkv-native-b0b1.bin 4000
```

AArch64 构建使用 Xilinx SDK 2018.3 的 GCC。NEON 基准可在 ARM 端独立运行，板组应将真实 ARM 和 DDR 计数作为新的板端证据归档。137/233 等 TCM 记录界限在 `sc/plan-f*.json`，TMA 独立带宽与 P2B 端口模型需要分别对待。
