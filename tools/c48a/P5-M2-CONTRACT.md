# C48A · P5-M2 官方 MTP 与前缀提交联调合同

以 P5-M1 b568689123c408f4c19e3b47a61ff68102a9c496 和 Gen3 ABI 0x00030002 为兼容基线。扩展寄存器、能力位和描述符是待 FPGA 确认的联调草案。现有寄存器与无扩展能力位的行为继续按 v3.2 解释。

## 草稿数值及数据传输

- FC 输入严格按 **embedding 在前、hidden 在后** 排列。先分别对两段使用各自的 pre-FC RMS gamma，再按 G64 动态量化。两组 gamma 与 Transformer 的输入、后置、Q/K 和最终 RMS gamma 均来自官方 checkpoint。使用 FP32 的 1 + w 和 C41/Wave2-C99 算术。固定数据布局参考 [vLLM Qwen3.5 MTP 实现](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py)。
- h 使用主模型最终 RMSNorm 后的 FP32，0.8B 为 4,096 B，2B 为 8,192 B。递归草稿下一轮使用草稿最终 RMSNorm 的 FP32。主模型在 Bond 0x4000 的残差向量是最终 RMSNorm **之前**的 h。当前 VOP 最终 RMS 只产生 A8 和 FP16 尺度，反量化会改变 FP32。
- P5-M1 的主机可在空闲时读取 0xA0104000 + s×4H。Tile DDR 写仲裁只接既有 DN、Conv、KV 路径，G3MC 缺通用 Bond→DDR export。P5-M1 VOP RMS 的合法目的地固定为 block 1280，两次 RMS 会共用目的地。FC 需要 2H/64 行量化码，紧接 ceil((2H/64)/32) 行尺度。直接用现有描述符无法组合这两路码和尺度。
- 已仿真通过的最小方案由主机预备 FC A8。此后用现有 15 条宏执行 FC、单层 attention/FFN、最终 RMS 和短词表 Top-1。草稿 KV 用专用 bank 和自己的 pos/ctx。P5 LM_HEAD_TOPK 支持 N<262144 且 N%16==0。CPU 在只读 u32 表内由局部 ID 查全局 ID。表按全局 ID 升序，硬件同分取最小局部 ID 等价于取最小全局 ID。目标用完整 248,320 词表。
- 建议新增 VOP subop=0x05 MTP_PREP，复用两次 RMS 和 G64。保持现有 256-bit 格式。src0_blk 和 src1_blk 分别指 FP32 embedding 与 h，各 H 个 little-endian FP32。dst0_blk 指 FC A8，n=H、k=2H，aux_id 指 MTP 的两组 64 B 对齐 gamma 偏移。三个区间不重叠。先写 2H/64 行码，再写合并后的尺度，最后发布宏完成。
- 建议新增 VOP subop=0x06 RMS_F32_TAP，在既有 FP32 RMS 管线处写向私有 Bond 窗。若确需跨轮保存或外送，再加 subop=0x07 EXPORT_SLOT，按确认的槽写 H×4 B 至私有 DDR 页。必须验证 49-bit 基址、64 B 对齐、区间归属、4 KiB 突发边界和最后 B。复用 Bond 时可免额外 DDR 写。建议 CAP_FLAGS[14] 声明草稿扩展。
- 拒绝后以真实目标 h 构造草稿的 canonical KV。slot 0 的草稿 KV 可保留。已提交的后续槽仍需回补，因为递归草稿 h 和目标 h 不共享位模式。回补只走两路 pre-norm、FC、输入 RMS、K/V、K norm、RoPE/KV pack。Q、注意力、FFN 和词表头均可省。

## 原子前缀提交

**先做 M2 Slot-0 快照。** 一次 START 生成 1 步和 2 步两份独立状态。建议 CAP_FLAGS[12] 表示此功能，bit13 表示 M3/M4 所有前缀。仅有 bit12 时，M3/M4 继续旧重放或降成 M2。无扩展时保持 v3.2 行为。

- DNE 的每条 128×FP32 行在第 1 步有序 RNE 完成时写 p1 候选，最后一步写 pM。Conv 同步保存三平面的历史。任意前缀版额外生成 p2/p3。仅备份 DNE 会破坏 Conv 重启一致性。
- KV 可共享单个暂存 bank。地址为 kv_layer_off + (old_seq_pos+s)×1088。只有已接受的 p 个记录能进入有效历史。下一轮覆盖未提交记录前不能读取它们。
- 初始目标 token 已知。在 winner[s] 首次不同于 input[s+1] 时提交 p=s+1，全中提交 M。原子发布 winner[p−1]、h[p−1]、state[p]、KV 游标和 cookie。p=0 走 DISCARD，legacy prefix=0 的零持久写语义保留。
- 所有候选的 Conv/DNE 和对应 KV 写均收到 B，才可发完成。SLVERR、cookie 错、超时或取消不更新 ACTIVE。取消在末笔 B 前继续持有 bank，迟到响应不得记入新作业。成功后一次锁存状态指针、KV bank、序列位置、下一 token 和隐藏态句柄。pending/armed 阶段冻结直接 BANK_SEL 写和旧 COMMIT。
- START 使用旧 EPOCH_CFG 的 M 和连续槽掩码，prefix=M 授权写入暂存候选。扩展模式的旧 MBX 在选择之前报 committed_prefix=0，逐槽 logits 结果照常，ready_mask 在扩展寄存器读回。

### 建议 MMIO 编码

所有字为 32-bit LE，完整字写，PA 低字后高字。仅在新能力位存在时访问 0x0260 及以上。START 锁存本次映射。

| 地址 | 名称 | 合同 |
|---|---|---|
| 0x0260 | PFX_CFG | bit0 arm，其他置零。空闲且已排空才可 arm。 |
| 0x0264 | PFX_REQ_COOKIE | 非零 u32 严格单调，独立于旧 16-bit epoch。复位并排空后才能复用。 |
| 0x0268/0x026C | PFX_DESC_PA | 49-bit PA，64 B 对齐，映射入已登记 DDR pool。 |
| 0x0270 | PFX_STATUS | [3:0] ready_mask；bit8 pending、bit9 drained、bit10 fault。 |
| 0x0274 | PFX_RESP_COOKIE | 本次快照与 mailbox 的 u32 cookie。 |
| 0x0278 | PFX_SELECT_COOKIE | 发布时回写已核对的完整 cookie。 |
| 0x027C | PFX_SELECT | [3:0] p；bit30 discard，bit31 生效。非法值、迟到 B 或 cookie 错误不得推进。 |
| 0x0280 | PFX_VISIBLE_POS | 已发布的目标位置。仅成功 SELECT 才推进。 |

PFX_DESC 为 64 B 小端。0x00 u32 魔数 0x31584650（PFX1），0x04 u32 版本 1，0x08 u32 M，0x0C u32 state span bytes，0x10..0x2F 四个按 p 升序的 u64 shadow PA，未启用为 0。0x30 u32 base position，0x34 u32 ctx_limit，0x38..0x3F 保留零。启动校验非零 extent、页对齐、49-bit 加法及池边界。所有 shadow 两两独立且避开 ACTIVE、KV 与其他租用区。STATE_ACTIVE 与 KV_SHADOW 兼容旧基址选择；已发布 base 单独持久锁存。

### 体积、带宽与资源

| 方案 | 额外状态容量与 HP3 写量/batch | 3.2 GB/s 串行代价 | 4.8 GB/s 物理服务下界 | 覆盖 |
|---|---:|---:|---:|---|
| M2 Slot-0 | 20,201,472 B | 6.313 ms | 4.209 ms | M2 任意前缀 |
| 全前缀 M3 | 40,402,944 B | 12.626 ms | 8.417 ms | M3 任意前缀 |
| 全前缀 M4 | 60,604,416 B | 18.939 ms | 12.626 ms | M4 任意前缀 |

每份 DN/Conv 为 18 × (16 × 128 × 128 × 4 + 6144 × 3 × 4)。额外草稿 KV 的两个 ctx=2048 bank 合计 4,456,448 B。0.8B 低池 ctx=2048 仅余 51,388,416 B，M4 的额外 DN/Conv 本身已超出。M2 加 16K head 和独立草稿 KV 仍有余量。2B 高池可评价全前缀 M4。任何 M4 无重放速度都必须同时满足池与带宽条件。

| 增量 | 新 MAC/DSP | 新存储 | LUT 签核项 |
|---|---:|---|---|
| PFX 原子发布与退役跟踪 | 0 | 地址、cookie、mask 和写队列；主要状态在 DDR | 控制预算 ≤1.5k LUT，需同版 OOC；重点检查 HP3 退役与队列反压 |
| RMS/TAP/PREP | 0，复用 RMS/G64 | 力争复用 Bond 角色，双输入至多 16 KiB | 打包预算 ≤1.5k LUT，需验证 RAM 端口和流水时序 |
| 短词表 Top-1 | 0 | PS ID 表为 32/64/128 KiB | 现有 RTL 已覆盖，新增 0 LUT；可选硬件映射另验 |

LUT 是拟议预算。可测指标在 CSV 中给出。P5-M2 的墙钟模型同时提供“快照串行暴露”和“全隐藏”两档。

## 黄金向量

prefix-events.bin 和 prefix-events.json 为同一组有序合成事件。独立 prefix_check.c 校验返回、phase 和可见 (state,pos,token,kv)。头为 <4sII>，每例 <6I> 给初始 state/pos/token/kv/max_m/事件数，每事件 <10I> 给 op/cookie/a/b/期望 status/state/pos/token/kv/phase。整数均小端。事件编号见 C99 枚举。

mtp-rtl 记录真权重在现行 P5 RTL 的可执行组件和 15 宏 MTP 层回放。参考输入包含在两路官方 RMS 前后的真实向量以及已打包的 A8。KV8 二进制分别保存有效历史和 1,088 B 黄金 shadow。raw/ 下包含真目标轨迹、文本与回滚证据。该套件的入口不是可在现役 P5 环境直接开启的聊天草稿选项。
