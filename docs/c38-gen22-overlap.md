# C38 Gen2.2 双缓冲候选套件

C38 沿用 C37 的宿主机加载协议、模型权重和 Gen2.1 分段回退。TC 投影以两块为一个批次在 SRAM 两套权重及配置缓冲之间交替。LD0 连续读两块权重，LD1 用矩形描述符装载静态配置，保留 QuantPack 预先写入的四份尺度行。每条热路径 TC 命令依赖 LD0、LD1 的既定相对票据。年轻批次已提交时等倒数第二张票，末批等最近一张票。TC 邮箱按序确认，完成前 112 块后可并行转换已经写回的输出，每块输出只转换一次。

DeltaNet 在 VC 行寄存器里缓存当前注意力头的八个 K 向量，并在进入行循环前加载每个头共享的两个门控标量。两趟点积、状态更新和累加顺序保持一致。TCM、VC 程序页和 DDR 映射沿用现有容量边界。每步的输入位置和影子状态选页在 START 前写入。

## 离线核验

在套件根目录执行 sh selftest.sh。它校验 SHA-256、双模型装载计划、RV32E 描述符传输和无效能力拒绝行为。

## P3 位流联调

核对 REPORT-C38.md 中列出的原生 W4 权重 SHA-256，使用预留的 DDR 池并取得控制与 DDR UIO 的独占锁。

0.8B 示例

    ./bin/valence_gen2_e2e --stages ./0.8B --weights /weights/0.8B-f1-gen21.bin \
        --uio /dev/uio0 --ddr-base 0x40000000 --ddr-size 0x20000000 \
        --clk-hz 200000000 --steps 1

2B 使用 ./2B、对应权重、--ddr-base 0x800000000 和 --ddr-size 0x60000000。时钟须填写实际值。Gen2.1 使用 --fallback-stages 指向已校验的 C36 分段镜像。

报告记录实测的冻结 RTL 拍数、频率折算与回归覆盖。P3 真板和 A15 独立全模型验收由下游按各自的频率和内存系统进行。


## 冻结 Tile 复跑

将 C37 归档的 p3-m2-replay-inputs.tar.gz 解压至专属内存盘，按其中的 staged.sha256 验证原始冻结源码。C38 报告重新使用同一份权重和归档的业务首步黄金输入。

    clang --target=riscv32 -march=rv32e -mabi=ilp32e \
        -DC37_CONTEXT -DC38_TURBO -c tools/c37/npc.S -o /private/ticket.o
    python3 -m tools.c38.schedule /c37/ctx-08b-start /private/c38-08b
    python3 -m tools.c37.link /private/ticket.o /private/c38-08b
    C38_PROFILE=1 bash tools/c37/replay.sh /private/stage /private/extras \
        /private/staged.sha256 /private/c38-08b /weights/0.8B-f1-gen21.bin \
        0x40000000 /private/replay-build

2B 链接使用 --base 0x800000000 --span 0x60000000，并以同一高池基址运行重放。具名测试输入目录在远端归档保留。
