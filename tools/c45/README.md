# C45 Gen3 Qwen3.5-0.8B 流式对话

先在 Linux 执行 `sh selftest.sh` 校验整包并离线试跑。可直接运行
`bin/gen3-chat-x86-64 --mock`。板上可执行文件位于 `bin/gen3-chat-aarch64`。

板组在已验收的 Gen3 v3.2 overlay 和 `valence_cbuf` 会话内运行。程序默认使用
`/dev/uio6` 控制窗和 `/dev/uio1` Bond 窗，支持参数覆盖。网页的
`board_session_gen3.sh` 负责热加载、互斥与恢复。C45 只打开已配置的设备。

```sh
./bin/gen3-chat-aarch64 --uio /dev/uio6 --bond-uio /dev/uio1 \
  --program 0.8B/single-m1.g3mc.bin --tcm 0.8B/single-tcm.bin \
  --w4 "$GEN3_WEIGHTS_DIR/w4.bin" --meta "$GEN3_WEIGHTS_DIR/scale-zp.bin" \
  --aux 0.8B/aux-0.8B.bin --tokenizer 0.8B/tokenizer-qwen35.bin \
  --plan-mode single --max-new-tokens 64 --think off --mode chat
```

上游 C44 的两套 M1 程序、TCM 和辅助目录按原字节随包附送。权重沿用已验收
C44 W-image，保存在 xu4090 的
`/home/zdp/ysyx-migration/artifacts/compiler-phase-c42-gen3-20261205-144139/W-image-0.8B/`。
复制权重后，在权重目录内用本包的 `weights.sha256` 校验 `w4.bin` 与 `scale-zp.bin`。
网页可通过 `GEN3_CHAT_DIR` 与 `GEN3_KIT_DIR` 指向本包，通过 `GEN3_WEIGHTS_DIR` 指向权重。

权重在 CLI 进程启动时加载一次。后续轮次接续同一份 DN、Conv、KV8 状态。
`/reset` 清理两套状态并把位置归零。上下文上限为 128，程序会为轮次结束符预留一个位置。
`/quit` 等待 AXI 写响应排空后退出。

遥测格式对应冻结网页契约。WALL 为本轮成功硬件启动的邮箱周期和。21 个累计计数器取
本轮差分。HP0、HP1、HP3 的 max-in-flight 是 FPGA 复位域高水位。当前 RTL 只有
硬件复位能清零这三项。DMA 字节为读有效减读停顿的 128 位传输字节，加 128 位写有效
拍的字节上界。冻结寄存器表未提供写握手字节数。

## 从源码构建

在仓库根目录运行 `sh tools/c45/build.sh /path/to/output`。交叉编译器可通过
`CC_AARCH64` 指定。导出词表使用
`python3 tools/c45/export_tokenizer.py tokenizer.json tokenizer-qwen35.bin`。
导出器的可选 `--unicode-header` 参数可重建仓库中的 Unicode 15.0.0 表。
