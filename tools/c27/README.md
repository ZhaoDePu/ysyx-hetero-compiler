# C27 实验工具

本目录依赖 C26 的 Python 参考器与 C99 投影库。从仓库根目录执行。只读使用 C26 模型镜像和 Gen2 RTL 交接包。运行真实权重实验时将输出放到新的专属目录，使用单线程 BLAS、低优先级执行，并先核对服务器内存余量。

| 入口 | 用途 |
|---|---|
| `python3 -m tools.c27.shortlist --help` | 生成 32,768 行的 W4+zp / MXFP4 草稿头并运行真实 MTP。传入 C26 的官方 tokenizer 目录、对应 vpack、C26 C99 投影共享库，以及 C23 冻结 prompts JSON。 |
| `python3 -m tools.c27.smoothing --help` | 用相同教师 token 比较无损 KV、KV8 和 dyadic K smoothing。Qwen2.5 使用 C23 的 `calibration-kq.npz` 与官方模型路径。Qwen3.5 使用 C26 官方 tokenizer 与 W4+zp vpack，并单独采集校准样本。 |
| `python3 -m tools.c27.waits program.json` | 从描述符读写足迹或分支路径生成相对 VQ 等待与必要的 FENCE。见下方 JSON 例子。 |
| `python3 -m tools.c27.tile OUTPUT` | 执行 320 个随机合法程序并生成 48 个 RTL 子集向量。 |
| `bash tools/c27/check_frozen.sh HANDOFF NEW_OUTPUT` | 校验冻结交接包 SHA-256、运行全内存对拍、故障与 epoch 测试及 400 ns TMA 微基准。需要 Icarus Verilog。 |
| `python3 -m tools.c27.tma_model C27_RUN C25_ARCHIVE C26_ARCHIVE` | 由原始 TMA 日志、实际模型字节和实测 MTP 接受长度重算 6 档吞吐。 |

Python 参考器使用 NumPy，真实文本路径使用 `tokenizers`。生成的轻量 Windows 套件携带参考脚本、词表索引、量化数据段位移、SHA-256 和原始 CSV/JSON。四份 `head32k.bin` 保留在服务器归档，以相同工具和记录的源 vpack 可重建。

## VQ JSON

队列编号由低到高为 LD0、LD1、ST、TC、VC、SC、NET。地址和长度为字节单位。缺省 `write` 为读。以当前各队已分配票号为锚点计算相对距离，距离 1 指该队最近发布的票号。跨四队及以上的依赖由阻塞 FENCE 表达。隐式同队 FIFO 由 VQ 负责。每个分支分别校验，要求每队的发射条数与合流处编码一致。

```json
{
  "commands": [
    {"name":"load","queue":0,"accesses":[{"space":"sram","start":16384,"size":64,"write":true}]},
    {"name":"independent","queue":0},
    {"name":"matmul","queue":3,"accesses":[{"space":"sram","start":16384,"size":64}]}
  ]
}
```

也支持 `{"branches": [[...], [...]], "suffix": [...]}`。每个命令可用 `"after":["name"]` 显式约束非内存依赖。Fuzz 使用限定的可执行操作集。Icarus 路径只验证真实 VQ 与 TMA 模块，以及整个测试内存窗口的最终内容。

TMA 命令可提供 `descriptor` 和程序级 `mpu` 半开区间，直接解析 v1 位字段。动态 ring、page、expert 参数通过 `bindings` 传入，要求在该 epoch 内稳定。矩形跨度保守保留行间空洞。TC、VC、SC、NET 的可见足迹由上游 IR 提供。使用 `--firmware-records output.bin` 可发射线性程序的 Gen2 64 B 记录，并由调用方按执行语义添加末尾 Fence。
