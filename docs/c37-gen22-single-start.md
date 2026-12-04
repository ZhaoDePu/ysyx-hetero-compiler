
# Gen2.2 单次 START 运行器

C37 按 Gen2.2-Final-v2 生成 Qwen3.5-0.8B 与 2B 的 RV32E 镜像。NPC 读同一份 C31L 的权重记录与层型，通过共享的 DeltaNet、Full-Attention 和词表模板发令。NPC 本地数据通路只读 TCM，因此固件不使用栈，只向 VQ 控制区写寄存器。TC/VPU 的 SRAM 操作跳过前 16 KiB。

VC 两个页面全程常驻，I2F.Q16 覆盖所有 S32 值。批量 QuantPack 直接写 A 面板和 TC 的动态尺度行，TMA 装载每组配置的前两行。词表端完成完整四窗投影及全局归约，NPC 消费四个 rank 邮箱事件和一项完整 token 邮箱事件，经 TMA 发布 DDR 结果。

上下文镜像按 token 位置读取原生 KV8 并逐条解包，暂存在 DDR 视图中。上下文最长 128，内存和指令层验证依据见验收报告。主机在 token 边界更新位置、影子状态页号并装载新 embedding。权重、两页 VC、TCM 模板及常量只在会话开始上传。完成 IRQ 到达前，主机保持当前可见状态代际。

## 离线检查

```sh
sh selftest.sh
```

离线工具执行实际 RV32E 镜像并检查 VQ 命令、SRAM 与 DDR 足迹、邮箱应答。数值精度和周期以真 RTL 与 Wave2 对拍表为准。

## 供 Board 组联调

以下示例适用于已加载 Gen2.2-Final-v2 位流的板端。按当前平台共用锁规取得控制 UIO 和 DDR UIO 的独占权，检查权重 SHA-256。C37 加载器按计划所需能力判断接口，GEOM_INFO 用于观察。

```sh
./bin/valence_gen2_e2e --stages ./0.8B --weights /path/to/0.8B-f1-gen21.bin \
  --uio /dev/uio0 --ddr-base 0x40000000 --ddr-size 0x20000000 \
  --clk-hz 200000000 --steps 1
```

可用 `--fallback-stages /path/to/c36/stages` 为同一命令提供 Gen2.1 回退路径。2B 需用 `--stages ./2B --ddr-base 0x800000000 --ddr-size 0x60000000`，以及实验镜像所用的高 DDR 保留窗口。Linux 将高池列为 System RAM 时，加载器会拒绝映射。

支持多步的上下文镜像与首步 RTL 镜像的验收范围分别列于报告。板端吞吐需在实际位流频率下用整机 SDK 日志计算。R4 的 Step 18 校准值只适用 Gen2.1 参考。
