# C50 · P6A 与 P5-M2 双版本部署

Step 24 使用签核 P6A，ABI 0x00030002，BUILD_ID 0x1D307077，
CAP_FLAGS 0x0000DCBF。签核位流 SHA-256 为
248bfae850cffddaf2e36b7b125ada8288ed1aa16f4bffa76afa92cf72985a05。
先由板组在独占会话加载，再运行纯只读预检：

    sh step24-preflight.sh /path/to/z15_gen3_p6a.bit.bin
    MODEL=0.8B CTX=2048 GEN3_WEIGHTS_DIR=/path/to/0.8B sh run-chat.sh --mtp-mode auto
    MODEL=2B CTX=2048 GEN3_WEIGHTS_DIR=/path/to/2B sh run-chat.sh --mtp-mode auto

预检校验传入的位流和完整套件，并用当前 UIO 读回三项签核身份。
可用 GEN3_CONTROL_UIO 覆盖默认 /dev/uio6。套件附带 P5-M2 的
step22-preflight.sh，旧签核位流用它检查。两版使用同一个聊天与 Board CLI。
主模型 W-image 与 C49 相同，按模型目录的 weights.sha256 核对。
沿用 C42 的双模型权重、低池 v1、高池 GEN3_DMA、原有最大 1024 输出、
M4 Prefill、动态看门狗和三行 WireParser 协议。

## 分派、回补和遥测

P6A 的修复文件是 official-16k/repair-kv-only.g3mc.bin，可从原
repair.g3mc.bin 复现。只有 GQA Word 0 的 subop 从 0 改为 1，
保留 QK_NORM、单槽、提交前缀 1 和 BARRIER。P5-M2 使用原文件及
C49 短扫。P6A 硬件按绝对 SEQ_POS 写 1,088 B 到影子槽。经过
B 全排空和 epoch 校验后，主机把记录转入影子 bank 内对应的紧凑槽，
以 BANK_SEL 仅翻转 KV pair。DN/Conv pair 和已提交前缀不随草稿回补改变。
下次用该对 bank 前最多镜像一条已提交草稿尾记录。

auto 带短文先验和滚动实测，M1 位置项在 P5-M2 为 0.124 ms/pos，
P6A 为 0.04719 ms/pos。pos 至少 256 时，若单轮只推进一个 token
且耗时达到同位置 M1 的 118%，立即回落并延后 64 个位置再探测。
连续两次实测有收益时恢复。always 强制使用可用草稿，off 仅关闭 Decode
投机。对 Web 的旧参数和三行文本字段均保留。

原 JSONL 调试接口可用，示例：

    sh run-chat.sh --mtp-mode auto --telemetry-json /tmp/valence-c50-session.jsonl

建议为每个会话分配单独文件。JSONL 仍包括 target_pl_ms、draft_pl_ms、
repair_pl_ms、host_sync_ms、mtp_mode_switches 和 hw_cycles_u64 等字段。
真板吞吐使用会话的 decode 墙钟，Prefill、草稿和修复时间单独看。

## 离线入口

执行 sh selftest.sh 校验 SHA 清单、模型/上下文参数、旧线协议和离线会话。
工具目录的 emit_repair.py、repair_fixture.py、mixed_rtl.py、results.py
可重建并核验编译器本轮的宏计划和 RTL 夹具。完整验证证据在 evidence/。
