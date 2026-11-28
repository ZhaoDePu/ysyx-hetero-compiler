# Valence Compiler C19 双口候选套件

本包面向 Phase 20A 上板联合验收。Qwen2.5 继续用原 S3-H2/KV8 权重和 tokenizer。视觉程序继续读原有 YHB 模型与黄金向量。套件包含 AArch64 CLI、视频服务、标准推理 CLI、读回微基准和双 HP 微基准。

## 安装和双口启用

1. 复制目录到板端，从该目录执行 `sh install.sh /DATA/valence-c19`。
2. 先完成硬件交付的 `hp1-ps-enable-audit.md` 真板门禁，核对启动镜像、HP1 时钟/复位、AFI FM3 128-bit、PAUSE 清零、DDR 围栏和缓冲所有权。控制设备继续由 UIO 独占。
3. 用相同模型、DDR 后端和时钟依次采集 `--dual-hp off`、`--dual-hp on` 和 `--dual-hp stripe4k`。`on` 使用中点，`stripe4k` 优先按 4 KiB 边界切分。显式开关需要已经完成第 2 步。
4. 通过真板门禁后，在受控启动脚本设置 `YSYX_DUAL_HP_READY=1` 并传入 `--dual-hp auto`。省略参数、显式 `off` 或未经确认的 `auto` 沿用单口。旧壳上的显式双口请求会报 `Z15_DUAL_HP_UNSUPPORTED`。

`YSYX_DDR_BACKEND=auto|cbuf|uio` 和 `--exec-mode` 独立。可缓存 cbuf 后端继续遵守原 UAPI v1 同步。Qwen `--trace-steps on` 输出每步 HP1 读写拍、字节和错误累计，`YSYX_QWEN_PROFILE=1` 同时启用 ARM 计时。退出、SIGINT 和 SIGTERM 会停发并等待排空，然后写回模式 0。出现 HP1 错误时先记录错误并确认是否成功排空，重新初始化目标数据后再按板端协议重试。

## 板端 A/B

```sh
export YSYX_DDR_BACKEND=auto
/DATA/valence-c19/bin/z15_dualhp_bench --backend linux --npu-mhz 200
/DATA/valence-c19/bin/z15_qwen25_chat --backend z15 --target auto \
  --weights /DATA/models/h2.bin --fallback-weights /DATA/models/model.w4a8.bin \
  --tokenizer /DATA/models/tokenizer.bpe --dual-hp on --trace-steps on \
  --prompt 'Explain a systolic array.' --max-new-tokens 64
```

微基准独占控制窗和其试验 DDR 地址，在模式 0/1/3 下分别跑 1D DMA、带步长的 2D TMA 以及 8 KiB 阈值两侧。输出每方向硬件周期、GB/s、相对单口提速、HP1 读写拍和黄金比对结果。填写实际 NPU 时钟。建议在空闲板卡和独立进程中运行该工具。

Qwen S3-H2 的 `--exec-mode p20a-tma` 和 `--exec-mode p20a-coalesced` 提供可复现的窄范围调度消融。读出、数值契约和权重文件格式保持一致。冻结 RTL 的性能结果及默认策略见本包报告。
