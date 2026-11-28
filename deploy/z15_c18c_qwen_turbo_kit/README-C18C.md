# Valence C18C Z15 候选套件

安装在新的目录并校验整套文件。

    sh install.sh /DATA/valence-c18c

C18C 沿用 C18B 的 chat.sh、S3-H2 权重和 tokenizer。默认检查文件长度。--verify-weights 或 YSYX_VERIFY_WEIGHTS=1 可进行内容 SHA-256 检查。

## DDR 后端与对照

默认 YSYX_DDR_BACKEND=auto。先持有控制 UIO 独占锁，再尝试 /dev/valence_cbuf。应用要求 ABI v1、64 B cache line 和 0x40000000 起的完整 512 MiB 池。cbuf 活跃时应用仅映射控制 UIO 与 cbuf。Board Agent 的驱动维护可缓存映射的独占权和双向 cache maintenance。

节点不存在或不可用时，auto 可使用同一个冻结池的 DDR UIO。节点权限错误、忙、ABI 不符或映射失败会直接报错。YSYX_DDR_BACKEND=cbuf 强制验证可缓存通道。YSYX_DDR_BACKEND=uio 强制旧映射，要求 DDR UIO 驱动处于已绑定状态。对传入了明确 DDR UIO 参数的旧调用保留其选择。YSYX_UIO_SCALAR_IO=1 仅适用于 UIO。

Step 14A 在 cbuf 驱动已经接管 DDR 池后可读取同一范围。基准单独报告 cache invalidate 与 memcpy，且只读数据。

    /DATA/valence-c18c/bin/z15_uio_read_bench --cbuf 42857472

没有 cbuf 参数时，基准在旧 DDR UIO 绑定状态对比 32 位与 64 位。

## Qwen 和 TinyLM 的板端追踪

    YSYX_DDR_BACKEND=cbuf YSYX_QWEN_PROFILE=1 \
      /DATA/valence-c18c/bin/chat.sh /DATA/models/h2.bin /DATA/models/tokenizer.bpe - \
      --exec-mode p18b --trace-steps on --max-new-tokens 64 --prompt 'Explain a systolic array.'

追踪输出包括 HAL DDR 读写、cache sync、CMDQ 提交、投影规约、Block-16、RMSNorm 和动态量化、RoPE/KV/Attention、SwiGLU 的线程 CPU 时间。旧的可显式选择的 p19a、MMIO 回退和 C18B 读回实验开关仍兼容。

TinyLM 的全稀疏区间在普通引擎空闲校验后直接准备并执行 MMIO，跳过扩展能力探测与 CMDQ 录制。若开启 YSYX_KV_PREP_TIMING=1，记录基础检查、CMDQ 选择、静态写和输入写四个准备阶段。显式 CMDQ 和非稀疏模型保留原路由。

完整证据与真板待测项见 REPORT-C18C.md。
