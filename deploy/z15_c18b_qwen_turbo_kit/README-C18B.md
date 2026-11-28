# Valence C18B Qwen 候选套件

安装到新的目录。安装脚本会核对整套文件的 SHA-256。

    sh install.sh /DATA/valence-c18b

沿用已校验的 S3-H2 权重、tokenizer 和可选 C12 权重。启动时检查文件可读性与精确字节长度。需要重新核对内容时，把 --verify-weights 放在路径参数之前，或设置 YSYX_VERIFY_WEIGHTS=1。

    /DATA/valence-c18b/bin/chat.sh /DATA/models/h2.bin /DATA/models/tokenizer.bpe \
        /DATA/models/model.w4a8.bin --exec-mode p18b --trace-steps on \
        --max-new-tokens 64 --prompt 'Explain how a systolic array works.'

auto 在 Phase 18B/19A 上沿用已验收的驻留 CMDQ。--exec-mode p19a 仍可显式选择 C18 TMA 实验路径。旧 Step 2-v3 Turbo 使用第三个路径的 C12 权重。如果确认只使用 S3-H2，可将第三个参数设为 -。

### Step 13 的 UIO A/B

在独占加速器时，可运行只读基准。默认对比同一 DDR 范围的 32 位和 64 位传输，并检查两次内容校验值是否一致。

    /DATA/valence-c18b/bin/z15_uio_read_bench 8388608

对同一聊天命令设置 YSYX_UIO_SCALAR_IO=1，可回退 32 位标量路径。默认路径为 16 B 对齐的展开 64 位访问，未对齐头尾以较窄的访问处理。

### Qwen 读回实验

YSYX_QWEN_C18B_REDUCE=1 启用片上 Q0.8 规约。YSYX_QWEN_C18B_REDUCE=2 还对 G64 的 Down 和全词表头启用无损 INT21 打包。这两档均保持稳态命令上传 0 B。冻结 RTL 上 GPU 回放耗时上升，默认关闭。报告提供软件参考和硬件采样的各自口径。

TinyLM 的 auto 在分配 CMDQ 方案之前判断已验证的稀疏 KV 区间。视觉模型沿用原有 CMDQ。
