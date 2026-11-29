# Valence Compiler C20 Phase 20B 候选套件

Qwen2.5 使用原 S3-H2/KV8 权重和 tokenizer。视觉模型继续使用已有 YHB 和黄金向量。安装命令为 `sh install.sh /DATA/valence-c20`，脚本先校验本目录文件，再安装 AArch64 CLI。

在 Phase 20B 上，`z15_qwen25_chat --exec-mode auto --gpu-offload auto` 读取 G11B 能力位，并在兼容的 S3-H2 会话中运行 SC 卸载。对照使用 `--gpu-offload off`。Phase 20A、18B、Step 2-v3 延用既有路径。显式 `on` 在能力不足时退出并报告原因。授信 `--dual-hp auto` 与 G11B 独立，板端需先核验 HP1 PS 配置。MMIO 和没有有效大块搬运的 YHB 跳过双口启用。

当前 S3-H2 Decode 内核覆盖 Q16 RMSNorm/G64 A8、Q24 Softmax 指数与分母、全词表稳定 Argmax。Block-16 规约使用已有实验档独立测量。Qwen 仍按原定点契约在 PS 处理剩余投影归并、RoPE、KV 与加权 V。整网性能判断和板端验证范围见中文报告。

推荐配对参数

```sh
export YSYX_DDR_BACKEND=auto
/DATA/valence-c20/bin/z15_qwen25_chat --backend z15 --target auto \
  --weights /DATA/models/h2.bin --fallback-weights /DATA/models/model.w4a8.bin \
  --tokenizer /DATA/models/tokenizer.bpe --exec-mode auto \
  --gpu-offload auto --trace-steps on --prompt 'Explain a systolic array.'
```

以相同输入将 `--gpu-offload auto` 改为 `off` 采集对照。记录实际板端频率、DDR 同步、GPU 程序加载字节、每步 token 和 PL 计时。
