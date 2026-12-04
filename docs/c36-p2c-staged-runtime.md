
# P2C-R4 分层运行器

C36 以低端保留池为默认窗口。从模型开始到词表结束，0.8B 每步需要 24 次层启动和 1 次词表头启动。NPC 记录、VC 微码通过控制 UIO 装载。权重和提交状态经同一 DDR UIO 映射共享，TC、VC、TMA 完成各层计算。PS 负责段切换、隐藏态和状态复制、epoch 核验与下一 token 的 embedding 装载。

按每个输入位置启动的二进制由 `C31L` 生成。交付计划包含 seed ID `248045` 后的八个贪心位置。工具也能为 0.8B 生成至 128 个位置，历史第九个 token 之后按每批最多 15 条紧凑 KV8 记录解包。计划外自由文本提示和 2B 板端整层镜像尚待接入。2B 软件回归在同一 C99 调度器的参考执行接口下使用 1.5 GiB 高端池。

分层运行器保留两份 DeltaNet 和卷积状态。新一代在最后一个词表头完成后发布，之前的阶段只动影子页。KV8 容量以 token 位置为单位提交，下一步只读已经提交的历史。P2C 收到 SLVERR 时停止本次操作并保留已提交状态，下一次新的进程启动从模型初始状态开始。

## 板端启动

由 Board 组在既有 P2C-R4 环境运行，不需要再次写入启动镜像。维持 Step 18 的共享加速器锁，确认 `/dev/uio0` 是 P2C 寄存器窗，`/dev/uio1` 的 map0 覆盖 `[0x40000000, 0x60000000)`。加载器检查硬件身份、UIO 资源和 Linux 的 `/proc/iomem`。当高端池还属于 System RAM 时会拒绝映射。

```sh
sha256sum -c SHA256SUMS.txt
sh ./run-z15.sh /path/to/0.8B-f1-gen21.bin /dev/uio0 1 > c36-board.jsonl
python3 ./detokenize.py ./tokenizer.json ./c36-board.jsonl
```

第一个 `commit` 预期输出 `token=198`。它是一个换行符，因此应同时查看日志中的 token ID。通过 1 步冒烟后，将最后一个参数改为 `8` 可验证后续 token。驱动命令也可直接用于已持锁的环境。

```sh
./bin/valence_gen2_e2e --stages ./stages --weights /path/to/0.8B-f1-gen21.bin \
  --uio /dev/uio0 --ddr-base 0x40000000 --ddr-size 0x20000000 \
  --clk-hz 149975887 --steps 1
```

各段的 `cycles` 是 PL 周期。`reload_ns` 记录 TCM、VC 写入及屏障，不含 DDR 常量上传。`host_stage_ns` 包含上述写入、启动和完成轮询。`wall_ns_including_weight_upload` 还包括首次装载权重与状态复制。实板首 token 的 PL 与 PS 时间应分别从原始日志核对。

## 离线自检和模型归档

```sh
./bin/valence_gen2_e2e.x86-64 --check-window \
  --ddr-base 0x40000000 --ddr-size 0x20000000
```

0.8B 权重是 436,871,168 B。远端文件位于
`xu4090:/home/zdp/ysyx-migration/artifacts/compiler-phase-c32-gen21-20261204-160018/models/0.8B-f1-gen21.bin`。
SHA-256 为 `f1db7394fda4da6b0e35a4f49ded84e1cfbf39a9d3384d6f7659d6bac329c887`。
`export.py` 将生成目录导出为板端计划，保留描述符、微码和运行时常量。校验器消耗的 `gold.bin` 和 `mail.bin` 留在远端归档。
