# C30 P2C 加载器与六步自检

先从交付目录运行 `sha256sum -c SHA256SUMS.txt`。下列两条命令执行纯离线检查。

~~~sh
sh loader/run.sh --plan
sh loader/run.sh
~~~

| 步骤 | 板端检查 | 隔离用例 |
|---|---|---|
| 1 | MAGIC、ABI、CAP、GEOM、START、epoch、IRQ | `step1-mmio-start-irq` |
| 2 | 64 KiB DDR → SRAM → DDR，最后写响应后才完成 | `step2-64k-roundtrip` |
| 3 | 5 种既有 TC 权重模式 | `tc-int8`、`tc-w4zp`、`tc-mxfp4`、`tc-mxfp6`、`tc-b158` |
| 4 | VC 微码、真实 DN 状态行及 FA/RoPE | 各 `vc-*`，真实模型锚点另见 `real-q35-*` |
| 5 | Gen2.1 密排 + 多 K 组 + s32 的完整 L0 QKV 投影 | `dense-qkv-0.8B-f1`、`dense-qkv-2B-f1`、`dense-qkv-2B-f2` |
| 6 | NPC 本地邮箱活跃期取数、校验 ACK、在同次 START 中控制后续作业 | `mailbox-local` |

Rung 1–4 及真实 C28 小片使用 C28 原始固件和黄金。新用例附每件二进制 SHA-256。加载器按顺序处理用例、将输出文件写入新目录，并验证整个 DDR 测试窗口与参考字节一致。默认仅查包；执行设备访问须显式指定所有映射。

由板端 Agent 核对位流主频及已保留、独占、非缓存的高端 DDR 映射。测试从高端池起点 `0x800000000` 覆盖独立用例声明的窗口并写入初始数据，使用空白测试池。示例变量由板端 Agent 按板壳填入，`DDR_OFF` 是设备 mmap 偏移、`MMIO_OFF` 是主机控制窗设备 mmap 偏移。存着模型或会话状态的池应留给推理。

~~~sh
sh loader/run.sh --case step1-mmio-start-irq --execute \
    --loader loader/p2c_loader.aarch64 --profile p2c --clock-mhz "$CLOCK_MHZ" \
    --mmio-device "$MMIO" --mmio-offset "$MMIO_OFF" \
    --ddr-device "$DDR" --ddr-offset "$DDR_OFF" --out rung1-new-log
~~~

将用例换为表中的下一项即可依次执行。测试读取板壳 cycle 计数器，输出 `milliseconds` 和读写有效载荷 `GB/s`，频点可选 `150 / 166.665 / 200 MHz`。结果等式也可以离线复算。

~~~sh
loader/p2c_loader.x86-64 --measure 166.665 707970 1 7487488 24576
~~~

`--stage` 可将核过哈希的 Gen2.1 原生密排镜像载入高端 DDR，不需 PS 展开。输入完整模型镜像由远端归档提供。此操作只写入镜像文件字节并保留其后的空间。

~~~sh
loader/p2c_loader.aarch64 --stage "$MMIO" "$MMIO_OFF" \
    "$DDR" "$DDR_OFF" "$POOL_BYTES" "$MODEL_IMAGE"
~~~

`--ps` 是完整模型固件的主机接力入口。它要求有 CPS1 标头、已完成设备侧软件发射/布局校验的多轮 `M=1` 固件，以及按该布局初始化的权重与新会话状态。每轮递交真实输入 token 和上轮可见状态；同 epoch 的完成 IRQ 后才合并四个 DDR Top-1 候选窗，然后发布新 DN/conv 页与 KV 尾指针。PL 周期与包含 PS 合并、重启的主机墙钟分开打印。此包步骤 6 是局部 TC 邮箱硬件自检。完整模型 CPS1 调度映像与 MTP 主机闭环另需全模型硬件门禁，运行步骤 6 无法代替。

~~~sh
loader/p2c_loader.aarch64 --ps "$CLOCK_MHZ" "$MMIO" "$MMIO_OFF" \
    "$DDR" "$DDR_OFF" "$POOL_BYTES" "$CPS1_NPC_BIN" "$VC_BIN" \
    "$FRAME_OFF" "$SEED0" "$SEED1" 8
~~~

NPC 邮箱 `0x88..0x9C` 位于 NPC 本地控制窗。P2C 发布的是 s32 输出行 0 的 lane 0。邮箱运行在固件内，PS 不在主机控制窗读写这些偏移。全词表 Top-1 走 DDR 四窗与 IRQ 交接。

归档包括 Xilinx SDK 2018.3 AArch64、x86-64 严格 C99 构建及 AArch64 ELF 依赖审计。实际板上 SRAM、映射、位流运行状态由首板联调填写。
