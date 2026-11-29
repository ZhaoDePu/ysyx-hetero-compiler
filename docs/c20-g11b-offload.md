# Phase 20B 的 Qwen G11B 执行路径

C20B 起只有显式 --gpu-offload on 会启用该实验路径。默认 auto 保留 C19 调度。

读取 `EXT_VER` 与 `CAP_FLAGS`。S3-H2 静态 CMDQ 会话需要 G11B、CMDQ 和 TMA 能力。原运行时执行接口与布局兼容，内核组在初始化时按 32 位字一次写入 SC 指令窗。运行时统计初始化和稳态的实际程序窗写入字节。

RMSNorm 的第一段在一个物理 8-lane 核上用 G11B 规约得到精确 Q32 平方和，在 SC 上计算 RMS。SFU 的 rsqrt 产生平方根种子，整数校正维持 Q16 黄金舍入。第二段启动 16 lane，每个有效 lane 独占一个 G64 量化组，产生精确 Q16、组尺度和 A8 packed words。这样规避 G11B 跨两个物理核的有限 rendezvous 可能提交半 Warp 规约的情况。A8 保留在第一半区供 TC 使用，DDR 工作区副本供应第二半区。维持原有双半区调度和 511.5 MiB DDR 上限。

Softmax 用 SC 计算每头的最大值、Q24 指数权重及分母。生产走模型的 Q24 指数表，原生 EXP SFU 的近似路径用独立夹具实测。完整 Q×K、KV 更新和加权 V 仍走原 Q16 主机路径。词表分片在 SC 计算两个稳定 Argmax，分别对应允许及屏蔽停止 token。主机仍产生从 TC 部分和归并出的完整 logits。当前路径不包含任意 K 排序或词表投影融合。

所有 G11B 作业使用页 0、关闭 XOR。输入、输出、局部栈均在第一 1 MiB 半区内。TMA 在槽 6 产出输入令牌，SC 在槽 7 完成并通过 CPU 核对 READY/PHASE 和 GPU fault。消费者在生产者健康后才提交。RMSNorm 的第二段再交换两个槽的职责。进程收到 SIGINT/SIGTERM 时停发，排空引擎后检查和回收会话使用的槽。

用 `tools/c20_emit_g11b.py --intrinsics <冻结 Phase 20B GPU/kernels/include>` 与封存的 RV32IM_Zicsr 工具链重建轻量内核字表。测试 `runtime/tests/c20_g11b_rtl.c` 覆盖 Q16、A8、尺度、Softmax Q24 与原生 EXP、稳定 Argmax 及停止 token 屏蔽。
