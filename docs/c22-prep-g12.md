# C22-Prep G12F 单核候选

该目录用于 Phase 22 硬件联调前的离线测量。入口是
[单核回放](../runtime/gpu/c22/replay.cpp)和
[静态规划器](../hetero_compiler/c22_plan.py)。现行 C21B 运行时继续使用原入口。

## 复现

需要 G12F Bank 独立交接归档、只读 GPU 源树、已安装的 Verilator 和 RV32
交叉工具链。令 `G12_HANDOFF`、`GPU_REPO` 指向这两处只读输入，`WORK`
指向专属 `/dev/shm/ysyx_compiler_c22`，`H2` 指向现有 S3-H2/KV8 权重。

    mkdir -p "$WORK"
    export TMPDIR="$WORK/tmp"
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export PYTHONDONTWRITEBYTECODE=1
    bash runtime/gpu/c22/build_rtl.sh "$G12_HANDOFF" "$WORK"
    bash runtime/gpu/c22/build.sh "$GPU_REPO" "$WORK"
    bash runtime/gpu/c22/link_replay.sh "$G12_HANDOFF" "$WORK" "$GPU_REPO"
    python3 runtime/gpu/c22/trace.py runtime/c11_qwen_ref.c "$WORK/fixtures/trace.c"
    gcc -std=c99 -O3 -Wall -Wextra -Werror -Iruntime \
      "$WORK/fixtures/trace.c" -lm -o "$WORK/bin/trace"
    mkdir -p "$WORK/fixtures/tensors"
    "$WORK/bin/trace" "$H2" "$WORK/fixtures/tensors" 32 \
      151644 8948 198 2610 525 264 10950 14817 13 151645 198 151644 872 \
      198 10525 358 2297 6910 10744 30 151645 198 151644 77091 198
    "$WORK/bin/replay" "$WORK/bin/kernels.bin" \
      "$WORK/fixtures/tensors/l00-s032-attn.dat" attn 0 32
    python3 -m hetero_compiler.c22_plan "$WORK/logs" \
      --code-bytes "$(wc -c < "$WORK/bin/kernels.bin")" --baseline "$C21B_CSV"
    python3 -m unittest discover -s tests

回放模式 `rms` 和 `swi` 使用对应张量文件，`top`/`tie` 使用
`s032-logits.dat`。真实定点张量取自固定 token 流经过真实模型后的 L0、
L12、L23。长上下文通过循环给定的 token 流产生，黄金 cache 与输出仍使用
原 C99 函数。`C22_PROFILE=1` 同时打印每个阶段的拍数、Bank 冲突与退休计数。
单核计时包含 job 发射及结束，DDR/TMA 与 SoC CDC 另记。

冻结硬件的 8-lane warp reduce 在两个 4-lane cohort 走到不同动态迭代时
会返回部分结果。可在第二个 scratch 子目录以
`C22_PORTABLE_COLLECTIVE=1` 重新构建 GPU 镜像，用显式 SRAM rendezvous
复现实验。回放启动前清空每 head 的 128 B epoch/确认列表。这条诊断路径
保证同一轮规约只使用完整 cohort，但耗时和与冻结 Q24 黄金的差异仍需验收。

## 接口缺口

- G12F 临时入口采用 RV32IM_Zicsr ILP32、8T/8W、`ebreak`。每个 warp
  的测试引导把操作、子任务与 warp 号装进 `a0–a2`。Phase 22 需要 ABI
  表示 8 个 warp，旧 `GPU_JOB` 的 2-bit warp 字段只能表示 4 个。
- 每半区 G12 页起点是本半区 `0xc0000`，前 32 KiB 属于 C21B 权重窗，
  G12 专属区从 `0xc8000` 起。`runtime_args` 规划 32 B，顺序为 `pos`、
  `seq_len`、`kv_pool_base`、`kv_tile_start`、`kv_tile_tokens`、`token_id`、
  `flags`、`reserved`，均为 little-endian u32。单核 benchmark 使用其中
  前两项，Argmax 测试用这两个字传 `first` 和 `count`。
- 已实测的 KV8 记录为每 token 四组 `64 B INT8 + 4 B scale`。
  规划使用 288 B 对齐 stride，每批缓存 480 token。长序列需要 PL 维护
  跨块 online max/sum/mix，并由 TMA 源地址递进。224 B patch 预算对
  预声明的有效长度与逐层 KV 写回位置成立，外部 DDR 环形布局与跨块迭代
  需要 Phase 22 设备 ABI。末端单 token 的逻辑 payload 4 B，DMA 回传
  应使用 32 B 对齐包，或提供直接返回 u32 的结果寄存器。
- 静态检查运行在逻辑命令图。TC/VC 投影仍按实际 tile 重新编码，另需
  同半区 SRAM 复制或通过 DDR 回填跨引擎数据。当前 C21B 命令数量超过
  一批上限。需要驻留描述符表和硬件 `EXEC_RANGE`/链式取指语义，或实测
  达标的发射器去重，再验证一次 START 的物理命令流。
- 建议 VC 支持全词表双路 Top-1，接收 Op 14 的 Q16 结果流。两路状态跨
  256 列分片保留，masked 排除 151643/151645，同分取小 ID。HP3 预取
  建议使用显式端口选择、每端口独立队列/完成令牌以及独立字节/并发计数，
  并保持同一物理 SRAM 半区的所有权规则。
