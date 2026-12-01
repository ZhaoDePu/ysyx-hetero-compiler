# C22C Phase 22B 调度候选

在 `YSYX_P22_SINGLE=1` 的命令链中设置 `YSYX_P22_OVERLAP=1` 启用候选。旧固件继续走既有能力探测与回退。未设置该环境变量时仍使用 C22B 调度。适用模型是 Qwen2.5-0.5B S3-H2/KV8。

- RMSNorm、注意力输出的 G64 量化和 SwiGLU 发令后预取下一投影首片权重。所用 SRAM 区间按当前模型形状验证，第一次 GEMM 前保留 TMA 和 VC 的各自完成条件。
- Block-16 的 Gate 结果留在 Half-0，以一次 Up 跨半区搬运接入 SwiGLU。复用的输入区间在编译时检查，后续 DMA 需要遵守旧的半区和对齐规则。
- LM Head 的 Op 14 Top-1 允许另一半区的下一片尺度预取先发。当前片完成后才允许复用当前半区或提交下一片 Top-1。

冻结 Phase 22B 的 `npu_busy` 同时覆盖 TC 和 VC。候选重叠的是 TMA 与其中一个正在执行的算子，保持 TC、VC 和最终 residual 的真实数据依赖。短上下文与 2048 的计数应分别分析，避免用首 token 周期替换长上下文证据。
