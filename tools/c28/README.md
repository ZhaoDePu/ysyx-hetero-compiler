# Valence Gen2 C28 P2B 首板工具包

适用 FPGA P2B ABI `0x00020001`，编译时的只读参考为 `cf1a1f9b`。目录中的可加载镜像包含 RV32E NPC、TCM 表和 VC 微码。Step 1–5 使用同一份向量完成冻结整 Tile VQ 的并行与 Serialize 回放。Step 6 提供三份真实分片、两类真实层的完整 CPU 黄金和参数化 24 层规划。

- `ladder/` 包含每个用例的 `case.json`、`npc.bin`、`vc.bin`、输入及 DDR 输出黄金。脚本按 Step 1、2、3、4、5、6 的顺序选择可执行分片。完整 Step 6 模板见 `decode/`。
- `case.json` 的 `ddr_writes` 描述稀疏输入，偏移相对 `0x8_0000_0000`。测试入口先清零显式预留的 256 KiB DDR 开窗。输出哈希覆盖各独立范围与完整开窗。每条作业同时记录描述符、命令票号、等待原因和访问区间。
- `ladder/sram-layout.json` 是与 C26 对照的绝对地址展开表，`tools/c28/layout.json` 是生成器输入。银行占用按用例触及的 64 B 行去重统计，并包含已加载 TCM。
- `checkup-v0.md` 与 `checkup-v0.json` 包含整 Tile 回放、独立 TMA v1/v2、预测口径、队列和逐 token 流量。CPU 黄金与 TMA/v2 原始日志另见 `decode/`、`tma/`。

## 离线检查

在套件根目录运行，Windows 可用 Python 3。此命令只检查本地文件。

```sh
python3 tools/c28/board_ladder.py ladder
```

有完整 `latest/` 交接时可重放冻结整 Tile。输出目录须为新目录。

```sh
bash tools/c28/replay_ladder.sh /path/to/frozen/latest ladder /path/to/new-rtl-logs
```

## P2B 主机执行

在板组确认 P2B 位流、独占进程、MMIO 设备和 DDR 高端预留区后使用。加载器先检查 P2B MAGIC、ABI、CAP 和几何，只有 ABI 核对通过才访问测试 DDR。DDR 参数必须为系统预留且非缓存的 256 KiB 映射。若板组已验证通过 `/dev/mem` 提供两个映射，MMIO 地址为 `0x80000000`，DDR 地址为 `0x800000000`；使用 UIO 时应传实际设备和 mmap 偏移。

```sh
python3 tools/c28/board_ladder.py ladder --case step1-mmio-start-irq --execute \
  --loader bin/board_loader.aarch64 --mmio-device /dev/uioX --mmio-offset 0 \
  --ddr-device /path/to/reserved-uncached-device --ddr-offset 0 \
  --clock-mhz 200 --out step1-result
```

确认 Step 1 后依次选择后续用例。省略 `--case` 会按阶梯顺序执行全部已生成的分片。传 `--serial` 可对比。脚本记录 epoch、RTL 周期和包含 START 的载荷带宽，按偏移逐段校对 DDR 后再核验整窗哈希。板端驱动、物理内存映射和时钟由板组提供。板上运行日志需要单独归档。

Step 6 的全模型规划仍要求跨 K 组归约、紧凑权重流式转换和自主结果发布；已对拍的 Step 6 镜像是代表分片。主调度器不会把声明性整模型模板加载到 TCM。
