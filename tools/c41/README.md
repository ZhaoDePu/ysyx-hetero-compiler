# C41 Gen2.2 KV8 热态路径

常驻视图包含 6 层 × 4 head × 128 位置 × 1,024 B。原始 1,088 B KV8
记录是唯一正式提交格式，视图可从该记录重建。DDR 工作池较 C40 净增 2 MiB，
视图区和隐藏态互斥。

参数头的第 21 字保存 C38 热模板位置，第 22 字存放已经导入的历史条数。
收到前一次成功 IRQ 后，顺序运行将该值设为 `pos-1`，本次只导入最新记录。
设为 0 可从原生 KV8 完整重建。ABI 错误终止本次运行，先前提交的 KV8 历史和
当前 DN bank 保持有效。跳步仿真需显式传入匹配的视图与前缀条数。

复制 C40 严格镜像，在副本依次运行 `python3 -B -m tools.c41.kv8 CASE`、
`tools.c41.cache.enable(Path(CASE))` 与 `tools.c41.gqa.enable(Path(CASE))`。
三个转换会验证旧微码槽、常量和原描述符布局。

```sh
clang --target=riscv32 -march=rv32e -mabi=ilp32e \
  -DC37_CONTEXT -DC38_TURBO -DC39_TURBO -DC40_NPC -DC40_TICKET_PREFETCH \
  -DC40_COLD -DC41_HISTORY -DC41_FAST_GQA -c tools/c37/npc.S -o "$private/c41.o"
python3 -B -m tools.c37.link "$private/c41.o" "$case" --base 0x40000000 --span 0x20000000
```

A15-R2 增加 `-DC41_ASIC_WORD`，使用源码要求的对齐字读取 TCM 配方。
VC 微码与数值合同相同。用 `tools/c41/replay.sh` 在独立目录构建探针，
P3-M4 使用签核 Tile 清单，A15-R2 使用便携包清单。

`trajectory.py` 从官方权重及 Wave2-C99 捕获真实 Decode 检查点。
`rms_probe.sv` 可独立复现真实 L0 RMS 归约，并定位 Verilator 5.020 与
Icarus 12.0、Verilator 5.044 的数值差异。
