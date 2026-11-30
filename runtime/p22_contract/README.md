# Phase 22 VC 黄金契约与回放包

此包交付冻结 Q16/Q24 计算合同、芯片侧接口提案、独立数值 checker 和
二进制向量。完整 C99 模型的五组冻结提示 408/408，fib 6/6。
GQA 使用 480-token 双遍流式规约。RTL、200 MHz 时序与三口性能留给 FPGA 验收。

- `contract-spec.md` 定义算术、FIFO/片段边界、CMDQ Link 和 HP 三口路由。
- `pool-layout.csv` 和 `pool-planning.json` 是 512 MiB 池的可核对地址账本。
- `cmdq-link-headers.bin` 是两个验证过的 ABI 头，不含可执行命令 payload。
- `exp-q24-le.bin`、`exp-q24.mem` 与 `rope-q16-le.bin` 由冻结 S3-H2 镜像导出。
- `vectors.json` 与 `vectors/*.in.bin`、`*.out.bin` 为输入、黄金和 SHA-256，
  GQA 另有每头的 `*.checkpoints.json`。
- `p22_vc.h/.c` 和 `check.c` 为零第三方依赖 C99 库与 checker。
  `vectors.py verify` 是独立 Python 实现，使用展开后的 K/V 算积；
  C99 使用打包 KV8 和 480 分段。
- `check_all.sh` 批量对拍。单个向量支持 Verilator 根据下面的记录头和
  数据布局直接读文件。

从包目录运行：

    sha256sum -c SHA256SUMS.txt
    python3 vectors.py verify .
    cc -std=c99 -O2 -Wall -Wextra -Werror check.c p22_vc.c -o /tmp/p22-check
    bash check_all.sh . /tmp/p22-check

## P22V 记录

输入前 16 B 为 `"P22V", op:u32, n:u32, arg:u32`。所有字段和输出均小端。
除 Top-1 选路 `arg=0/1` 外，`arg=0`。

| op | n 与输入 payload | 黄金输出 |
|---|---|---|
| 1 Top-1 | 151,936，i32 Q16 logits | 4 B 选路 token，再附 16 B 双路诊断 |
| 2 RMSNorm | 896，x:i32[n], gamma:i32[n] | Q16:i32[n], A8:i8[n], scale:u32[n/64] |
| 3 SwiGLU | 64 的倍数且 ≤4864，gate:i32[n], up:i32[n] | 同 RMSNorm |
| 4 RoPE | 头数，cos/sin:i32[64], x:i32[n×64] | rotated:i32[n×64] |
| 5 KV8 pack | 4，K0/K1/V0/V1 合并 i32[256] | 4×68 B 紧凑 KV |
| 6 GQA | 1–2048 有效 token，Q:i32[896]、KV:u8[n×272] | 同 RMSNorm，n 输出元素为 896 |

真实样本使用 C22-Prep 归档的冻结 S3-H2/KV8 激活。合成样本覆盖词表
边界平局、屏蔽、INT32_MIN、RMS 零、饱和、EXP LUT 临界值、长上下文末位置
及 480/481、2,048 token。生成过程在编译器仓库
`runtime/p22_contract`，通过 `export_rom.c` 和 `vectors.py generate`
复现。包含 P1 全量 logits 的回放日志及哈希在远端归档，权重留在原模型仓。
