# Valence C20B Z15 生产候选套件

默认 `--exec-mode auto` 使用 C19 Qwen 高性能 CMDQ 路径，并保留 TinyLM 小块搬运回退修复。G11B 调试只在显式 `--gpu-offload on` 时启用，`auto`、省略以及 `off` 均保持高性能路径。只在有 Phase 20B G11B 能力且支持静态 S3-H2 CMDQ 的壳上使用实验档。

复用已安装的 S3-H2 权重和同一 tokenizer。H2 SHA-256 为 `fb6bc64c1e831bae530e19b15937e8475b8fe506ea8dab0372345065f98ed787`。需要对 Step 2-v3 自动降级时，继续传入既有 C12 KV8 文件作为 `--fallback-weights`。此包包含程序，不重新分发权重和板壳。Linux 安装前核对全包 SHA-256 并使用新目录。

    sh install.sh /DATA/valence-c20b
    /DATA/valence-c20b/bin/z15_qwen25_chat --backend z15 --target auto \
        --weights /DATA/models/h2.bin --tokenizer /DATA/models/tokenizer.bpe \
        --exec-mode auto --gpu-offload auto --trace-steps on \
        --prompt 'Explain a systolic array.'

按现有板端部署指引配置 DDR 后端。双口 `auto` 仅在板端确认 PS HP1 配置后授信，沿用既有 `YSYX_DUAL_HP_READY=1` 流程。现包完成的是冻结 RTL 与软件验收。

`--backend p21a-reference --target p17` 是开发用软件仿真后端。它对 Phase 21A 草案运算与流量建模，默认板端跑法保持 `--backend z15`。详细验收记录见 REPORT-C20B.md。
