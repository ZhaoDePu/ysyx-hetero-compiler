# C32 Wave2 数值参考与 P2C 投影联调

本目录实现 Wave2-C99 数值参考、TC 原始 s32 幅值审计、在线 G64 A8 测试路径和 P2C 测试包生成器。

- `model.py` 调用冻结 Wave2 C99 算术，在量化投影出口记录 TC 饱和后的原始 s32。逐投影选择已验证的快速转换或完整范围转换。真实 DN、conv 和 KV 的软件轨迹随评测保存。
- `cast.py` 生成 40 B 快速、160 B 全范围和 232 B 带幅值检查微码。快速路径要求输入属于 `[-4194304, 4194303]`。
- `activation.c` 与 `g64_entry.S` 生成 P2C SC 在线 G64 桥接。TC A 面板保持 64 B 一行，M=1 使用其中前 8 B。激活尺度采用 G64 动态 Q16 语义，装载到 TC 配置行时编码为 binary16。
- `g64_tile.py` 为 RMSNorm 到 QKV 首片、SwiGLU 到 Down 首片生成真实权重用例。`g64_projection.py` 使用过程式 NPC 循环，将在线 A 面板送入完整 Layer 0 QKV 的 192 个 TC 作业。
- `kit_fixture.py` 从已有逐字节通过的用例生成板端自检条目。`report_metrics.py` 将原始 RTL 计数和模型幅值写入 CSV/JSON。完整层和全模型周期字段由对应验收生成。

用 `python3 -B -m unittest discover -s tests -v` 运行单测。归档包含冻结 RTL 锚点、原始仿真结果及用于复算的波形边界事件。当前固件覆盖三个独立 P2C 片段，C31L 表提供 24 层配置数据。完整 Layer 0、Layer 3 及 CPS1 自主吐字仍需整链调度和逐字节闭环。
