# Gen3 v3.2 Step 19

套件使用 128-token 二进制 aux 目录和 v3.1 形式的 G3MC 头。控制器身份必须是 `0x5a313547 / ABI 0x00030002`。首次运行前核对板壳发布记录给出的控制 UIO、Bond 输入窗口和连续 DDR 池。默认控制设备为 /dev/uio1。DDR 使用 /dev/valence_cbuf，其物理基址和范围通过驱动读取。使用 UIO 型连续池时，可用 `--pool-uio /dev/uioN` 指定并核验其 sysfs 范围。驱动按 64 B 或 4 KiB 对齐放置权重、元数据、aux、双份 DN/Conv、双份 KV 和可选 FP16 词表。

板级 §7 MMIO 表描述控制、TCM 和邮箱。它不提供初始隐藏态的写入通道。当前 CLI 接受板壳映射到 UIO 的独立 1 MiB Bond 数据窗口，通过固定 16384 B 偏移写紧凑 FP32 embedding。请将板壳交接明确给出的该设备用于 BOND_UIO。此 UIO 我们只在真实板级绑定后选择，避免以普通控制页或 DDR 池代替。

在已完成板壳绑定的板上，从套件根目录执行

```sh
BOND_UIO=/dev/uioN ./step19.sh 0.8B /run/media/mmcblk0p2/W-image-0.8B 248045 2
```

脚本逐文件验证套件与 w4/meta，探测 ABI 和能力位，按需选择 279 或 303 条宏图。2B 需要大于默认 512 MiB 的预留物理池。额外参数按位置传给 CLI，如 `--freq-mhz 166.665`、`--timeout-cycles 50000000` 和 `--reset-counters`。root 或 udev 权限需要由板侧准备。

若设置 `MTP_M=2..4`，同时提供 `DRAFT_TOKENS=/path/drafts.txt`。每行对应一次目标验证，包含 M−1 个来自真实草稿侧的词号。Host 先试算、比对贪心赢家，再重放确认前缀。可见页只在 epoch、前缀、结果和全部 AXI B 响应通过后翻转。每次提交前复制有效 KV 历史至影子页，再写当前记录。虚拟和真实缓存路径均遵循此发布顺序。Host 读取批量邮箱和实际 24 个性能计数器，`mbx_cycles` 是最近一次 START 的周期。

设置 `FP16_HEAD=/path/head.f16` 选择能力受控的精排宏，文件为按词号排列的 248,320 × hidden_dim 小端 FP16。所有 M 档都提供正式试算宏。默认用 W4 直接选词。CPU 驱动只在相同试算与重放结果通过后发布。

## RTL 自动化入口

P4-M2 复刻使用固定 `ce036e4e` 的控制与 GQA 子链。C44 的 v3.2 行为后端通过同一严格 C99 Host 执行，并对实际模型权重和 C41 状态做对拍。运行启动与取消保护可用 `sh selftest.sh`。

整层 P4-M3 提交后，可用 `python3 source/tools/c44/p4-m3.py RTL_DIR ADAPTER PACK_DIR OUT_DIR` 一键运行。ADAPTER 是该硬件提交的可执行测试夹具入口，接收 `--rtl/--sim/--fixture/--aux/--output`。PACK_DIR 指向 Wave 3 共享包。夹具应通过板壳的 AXI-Lite 与内存模型加载 case.g3mc.bin 与 aux，将每个 case 的实际 SRAM/DDR/邮箱结果转储成黄金同名文件，写出 result.json 的 starts、error、wall_cycles、last_b_cycle、barrier_cycle 和 §7.3 具名计数器。校验器执行双模拟器、双模型、两位置的 L0、L3、FINAL 共 24 组，并要求写回先于屏障。独立 L0/L3 无目标词号，FINAL 包含真实 Top-1。通过全部实测才可申报整层验收。
