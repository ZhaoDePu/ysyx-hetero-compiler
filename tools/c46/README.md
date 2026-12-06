# C46 Gen3 长上下文流式对话

从套件目录运行 `sh selftest.sh`。它核对完整清单并试跑两种模型、四个上下文长度，离线 `--mock` 无须权重或设备。

板端加载器使用已有 Gen3 v3.2 位流和已有控制、Bond UIO 设备。默认设备分别为
`/dev/uio6` 和 `/dev/uio1`。在已建立的 Board 独占会话内运行。

```sh
MODEL=0.8B CTX=2048 GEN3_WEIGHTS_DIR=/path/to/0.8B sh run-chat.sh
MODEL=2B CTX=2048 GEN3_WEIGHTS_DIR=/path/to/2B sh run-chat.sh
```

CTX 支持 128、512、1024、2048。`PLAN_MODE` 支持 single 和 dual，`MAX_NEW_TOKENS` 最高 1024。
每轮仍须为 ChatML 结束符保留空间。每轮选择发送给模型的 token 受 aux 头 W11 上限约束。
`/reset` 清理双份 DN、Conv、KV8，`/quit` 等待写响应排空后退出。

低池使用 ABI 1 `/dev/valence_cbuf`，512 MiB 原保留区足够。
2B 需要已保留的 1.5 GiB 高端物理池、覆盖该地址的 FPGA 数据通路和 DMA 可用的 ABI 2 cbuf。
Board 当前提供的 v2 诊断驱动带 `CPU_ONLY`，C46 会在启动 PL 之前报错退出。
可用 `CBUF_DEV` 或两种 CLI 的 `--cbuf-dev` 指定已验证的设备。
窗口映射逐个关闭，缓存同步使用原有 ioctl 号和相对池偏移。

两个模型共用 `0.8B/tokenizer-qwen35.bin`。成熟的 128 上下文默认 `aux-0.8B.bin`
及各上下文命名的 aux 产物均在套件中。新增参数保持原网页线协议，网页部署脚本可传入相应模型的
G3MC、TCM、aux 和 cbuf 路径。

权重继续使用 C42 的紧凑 W-image，见 xu4090
`/home/zdp/ysyx-migration/artifacts/compiler-phase-c42-gen3-20261205-144139/W-image-0.8B/`
和同目录下的 `W-image-2B/`。分别使用随包的 `0.8B/weights.sha256` 或
`2B/weights.sha256` 校验实际 `w4.bin` 和 `scale-zp.bin`。

编译方法为 `sh tools/c46/build.sh /path/to/output`。Xilinx SDK 2018.3 工具链位置可通过
`CC_AARCH64` 覆盖。在新编译器仓库根目录可用 `python3 -m tools.c46.pack` 重建 aux 和池布局。
