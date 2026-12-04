# C33 P2C 零 SC 在线量化

`quant.py` 生成 704 B VC 微码。G64 组宽范围为 1–96 组，实测有限输入幅值区间为 ±128。量化阈值用整数残差校正。按小端字节顺序写出八行计算面板与 binary16 尺度。

`model_projections.py` 装配真实 0.8B RMSNorm/完整 QKV、SwiGLU/Down 的三种回放。`ffn_graph.py` 从 C31L 目录读取真实 Gate/Up/Down 或 Q/K/V 权重位置，并发射多投影 NPC 过程式链。`lm_head.py` 用同一调度重放真实词表的三个分片。投影前的 A 面板由片上 VC 动态写出，TMA 用测试互斥区保存需要跨布局重排的中间行。

`rms_probe.py` 将 A13 的 RMSNorm 逐行 DOT、归约标量及输入输出记录到 DDR，供 Verilator 与 Icarus 在同一固件及测试夹具下对拍。数据比较时保留全部失败日志。

板端用例由 `kit.py` 从实际 P2C 逐字节通过的固件生成。全模型 CPS1 需要补齐完整 DeltaNet、Full-Attention 与持久状态提交。包中固件仅供明确列出的自检范围使用。
