# C48C · P5-M2 官方 16K MTP

Linux 主机使用已验签 P5-M2 的 ABI 0x00030002、能力字 0x00005CBF 及 BUILD_ID 0x821f0f6b。位流 SHA-256 为 17ed0b7fbaee6bce1ac99e8f93eeb7a9240dbe110c3d8acb3937263fa9154d06。

主模型运行带 TAP 的 C47B 模板。完整词表 Head 消费原 A8 后，TAP 在 Bond 0x18000 按 slot 输出归一化 FP32。草稿的 PREP 读取暂存在 Bond 0xC000 的 embedding 和已保留的 TAP。其 A8 及 FP16 尺度直接落入 TC 工作区，主机仅负责普通词嵌入装载与缓存维护。保留每 token 两原有 KV 区域和 PFX 的目标快照。草稿与目标使用各自的缓存。

草稿绝对位置从 1 起。打包形式不依赖新增硬件指令。现有 GQA 将 SeqPos 送入 RoPE，以 CtxLen 扫描紧凑历史，在 shadow 的绝对槽写 1088 B。成功提交后主机把该记录同步到 active 的紧凑槽。拒绝时发布 Slot-0，其 KV 保持有效。命中两槽后用目标 Slot-0 的 TAP 和真 token，运行 9 条合法宏回补第二条记录。回补保留 Q/K/V、QK Norm 和 GQA，省去 O、FFN、最终 Norm 与词表头。

软件按硬件排空顺序选择前缀，失败时禁止继续使用产生歧义的会话。目标事务请求失败可安全丢弃。目标前缀已成功发布后，若后续草稿修复失败，主机终止当次会话。M4 分块 Prefill 沿用旧子槽语义，每个提交位置的 companion KV 依次预热。EOS 草稿交给一次目标 M1，避免把 EOS 当作可提前发出的第二个 token。

套件内的两个 official-16k/ 目录随模型计划一起安装。目标 W4 主镜像和 META 使用随包 weights.sha256 核对。将 GEN3_WEIGHTS_DIR 指向该目录后运行 run-chat.sh。常用变量 MODEL、CTX、PLAN_MODE、MAX_NEW_TOKENS 以及 --prefill-chunk 参数保留。可显式选择 --mtp 2 --draft mtp，或让签核构建在默认 auto 下选择官方 M2。显式 --mtp 1 和 --draft off 保留普通解码。旧 P4/P5 固件按原路径启动。

step22-preflight.sh 在已有平台和驱动上只执行清单校验及 MMIO 只读身份探测。可传入待校验位流路径，或通过 GEN3_CONTROL_UIO 指定控制设备。
