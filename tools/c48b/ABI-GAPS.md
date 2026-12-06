# C48B · P5-M2 对接与复现

复核对象为 FPGA 提交 882280fadc7a7d458fe1973ae5db55a0124301ef。主机以 CAP_FLAGS 的 7、12、14 位及明确匹配的 BUILD_ID 筛选候选，传输验收未完成时选择 C47B 路径。

## PFX1

0x0260..0x0280 寄存器和 64 B 描述符复用 C48A 合同。M2 先配置基础寄存器和两个输入，再 flush 描述符并 arm。只在 pending、drained、cookie 和两槽结果都正确时选择前缀。p=1 发布额外快照，p=2 发布原始 shadow。注入失败后，按硬件状态丢弃仍在 pending 的事务，已自动退役的事务不再接收 SELECT。草稿缓存修复失败将阻止会话继续，避免静默读取旧历史。

## TAP 与 PREP

基线程序在完整 LM Head 之后、最终 BARRIER 之前插入最终 RMS_F32_TAP（VOP 0x06）。该指令保留标准最终 RMS 的 A8 产物供 LM Head 使用，独立计算的 FP32 结果写到 Bond block 1536 起始。每槽为 H×4 B，按实际模型 H 参数铺开。草稿 PREP（VOP 0x05）用残差区暂存有效 embedding，读取所选 TAP 槽，并写至 A8 的 33 或 66 行。两组 gamma 分别由 FINAL AUX 项 W3/W4 提供，FC 排序为 embedding 后接 hidden。TAP 各模型 64/128 行已逐字节验证。

已确认阻塞位于 z15_gen3_wave4_vop.sv 的 n_out_ready。RMS 分支受 quant_in_ready 控制，PREP 分支在 N_OUT 无此保护。候选源码用真实激活分别丢失 56 个和 116 个 beat，停在 N_OUT。修订后需用同一向量确认量化器反压时源保持数据、第二组 RMS 动态 gamma 生效、最终 A8 码和两行 FP16 尺度完全一致。

## 草稿 KV

官方草稿首条的绝对 RoPE pos 为 1，当时有效历史为 0。候选的 z15_gen3_vpu_kv_ddr.sv 使用 record_offset(job_seq_pos) 计算写槽。不同的 seq_pos 和 ctx_len 能分别控制 RoPE 和历史数，却无法让首条写入索引 0。推荐显式草稿模式以 ctx_len 作为紧凑写槽，保留绝对 seq_pos 供 RoPE。必须验证首条和下一条、页界、ctx=2048 上限及 AXI B 的可见性。

repair.g3mc.bin 的 GQA opcode 4 / subop 1 为联调提案。P5-M2 现有 dispatcher 仅接受 GQA subop 0。回补输入为对应真实 token 与前一已提交目标 TAP。走 PREP、FC、输入 RMS、K/V、K RMSNorm、RoPE、写 1088 B、最后 B 等待及 BARRIER。无 Q、Softmax、FFN 或草稿 LM Head。附带双模型各 3 个真实 packed KV8 记录。旧软件逻辑 KV 将一部分零表示成 FP32 负零，回放以原生 int8 零规范化后逐字节对比解包数据。

## 启用验收

1. 扩展 RTL 下重跑 TAP、PREP、草稿 pos=1/2、页界、canonical 修复及多槽候选回滚。
2. 完成 Linux 设备端绑定，验证同一会话的 TAP 留存、KV bank 所有权、同步、淘汰与 /reset。
3. 对签核位流核对 BUILD_ID、扩展能力、冻结 ABI 及现场内存池后，进入 Step 22。
