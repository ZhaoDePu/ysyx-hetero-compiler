# C49 运行时与验证

C49 的官方 MTP 快速路径限定 P5-M2 签核硬件。身份为 ABI
0x00030002、BUILD_ID 0x821f0f6b、CAP_FLAGS 0x00005CBF。旧平台仍使用原有派发。
两种模型沿用 C48C 目标与 16K 草稿程序以及原始词表、权重和池布局。

- `--mtp-mode auto`（默认）先测一次同路径 M1，使用最近八次 M2 的总耗时与
  总推进 token 数估计平均成本。每次按当地位置的 M1 基线归一化，M1 基线用
  本机会话实测更新。冷启动的短文 τ 先验为 0.8B 1.77 和 2B 1.46，并按
  位置上调。三次最少样本后，单 token 成本超过同位置 M1 3% 即暂停。
  暂停后 32 个位置探测，深位置失败后 64 个位置探测。连续两次低于同位置
  M1 成本 4% 才恢复。单步结果与此前已提交状态继续有效。
- `--mtp-mode always` 保留硬件允许时的强制投机，用于 A/B。`off` 在
  Decode 全程 M1。三档都保留可用硬件上的 M4 分块 Prefill。
- M1 回落期间用已验签的短扫回补同步草稿历史，维持随时返回 M2 的能力。
  `off` 完全跳过草稿装载与回补。9 宏回补保留绝对位置，历史部分至
  多扫一条。真实 16K 草稿预测仍扫自己所需的完整历史。
- 两个目标 KV bank 保存已提交前缀的长度。下一次提交前复制欠缺的尾部，
  然后两边共用同一个有效前缀位置。M1/M2/M4 分别最多复制
  6,528/13,056/26,112 B。失败的事务没有发布权。

## App 参数与遥测

通过既有启动参数传 `--mtp-mode auto|always|off`。页面正常工作只需当前
WireParser。三行文本仍为 `prefill ...`、`z15 wall=...`、`gen3 perf ...`，
字段顺序维持原协议。`mtp_m` 表示可用槽档，`mtp_rounds` 和 `mtp_tau` 只
统计实际执行的投机轮次。纯 M1 自动回落轮次不进入 τ。M4 Prefill 仍以
`prefill_chunk` 单独表示。

硬件会话可加 `--telemetry-json /writable/session.jsonl`。Chat 每轮追加
一条，Board 每次命令追加一条。页面可以独立消费该文件，无须把 JSON
混入 stdout。

| JSON 字段 | 口径 |
| --- | --- |
| `prefill_ms` | 提示词整段主机墙钟 |
| `target_pl_ms` / `draft_pl_ms` / `repair_pl_ms` | 各类作业的硬件周期按 `--freq-mhz` 折算，默认 166.665 MHz。target 含提示词和生成 |
| `target_wall_ms` / `draft_wall_ms` / `repair_wall_ms` | 同类作业从准备到邮箱确认的 CPU 墙钟 |
| `host_sync_ms` | 已计时的目标 KV 尾部、草稿 KV 记录复制与 PFX 请求页同步。与各类墙钟有交集 |
| `mtp_mode_switches` / `kv_sync_bytes` / `jobs` | 实际模式切换、同步目标 KV 字节与成功排空的作业数量 |
| `hw_cycles_u64` | 64 位原始计数，包含 wall、tc、dne、vpu_gqa 与 wse_hol |

每个成功作业对 32 位事件计数取无符号差，再累加到 64 位。HP
最大在途值是高水位，按硬件读值保留。`--timeout-cycles N` 显式覆盖默认值，
默认是 300,000,000 拍加 80,000 × history × active_m。

## 验证入口

- `sh tools/c46/build.sh OUT` 构建两套严格 C99 CLI。
- `tools/c49/control_check.c` 检查低命中暂停、探针恢复、计数器回绕与尾部复制。
  `tools/c49/session_check.c` 使用 C99 寄存器模拟检查两种模型的启动、取消保护、
  PFX p1/p2、M4 Prefill 和动态切换后的两类 KV。
- `python3 -m tools.c49.short_scan --help` 生成冻结版短扫矩阵。经签核 Verilator
  测试夹具核对后，`tools/c49/evidence.py` 从原始日志和 DDR 黄金导出 CSV。
- `tools/c48c/wire_check.py` 将两模型和四种上下文的真实 CLI 线协议送进网页
  WireParser，验证逐字节接收。
