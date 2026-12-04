
# C31 Gen2.1 验证件

C31 面向冻结 A13 和 P2C-R2。交付包含全域 Q16 转换、真实 QKV、真实 DeltaNet 状态批写、模型目录和 P2C 自检。完整 Layer 0/3 和 CPS1 全模型入口仍在验收门槛前。套件内两个模型目录以 C31L 标记，供后续固件读取，不走 CPS1 启动入口。

## 离线与板端自检

在套件根目录运行下列命令。

~~~sh
sh run.sh verify
sh run.sh plan
~~~

板组准备实际主频、控制窗口设备和测试用高端 DDR 映射。三个 C31 隔离用例为 c31-dn-batch、c31-08b-l0-qkv-full-cast 及 c31-2b-l0-qkv-full-cast。按下列方式逐个执行。

~~~sh
sh run.sh --freq-mhz "$CLOCK_MHZ" --case c31-dn-batch --execute \
  --mmio-device "$MMIO" --mmio-offset "$MMIO_OFF" \
  --ddr-device "$DDR" --ddr-offset "$DDR_OFF" --out c31-dn-new
~~~

CLOCK_MHZ 支持 150、166.665、200。每个用例会改写其声明的测试窗口，请使用独占、空白、非缓存映射，绕开已有模型或会话。模型镜像在远端归档，取得对应镜像后核验 MODELS.sha256。加载器的 --stage 可放置经过校验的原生镜像。全模型 --ps 另需通过完整模型门禁的 CPS1 镜像。

## Q16 转换合同

每轮取带符号字 t，令 r = sat32(t + INT_MAX)。sat32(r + 1) − r 在 t 为负时为 1，其余为 0。令 t 按模 2^32 左移一位可依次取得所有原始位。高 16 位按有符号数累加，低 16 位按无符号数累加。两者落在 C30 偏置位转换的精确区间。低位乘 2^-16 仍精确，最后一次 FP32 加法执行 RNE。此推导覆盖全部 s32，包括 INT_MIN 和 INT_MAX，计算路径无数据相关分支。

q16.vcs 的 160 B 微码可独立装载。与冻结常用例程和 C26 扩展链接后的库为 1,220 B，入口地址见 vc-gen21-c31.json。投影夹具将长转换拆成最多 12 个 64 B 行的 VC 作业，以通过 P2C 的 65,535 拍无完成看门狗。

tools/c31/metrics.py 将封板源码、测试脚本、原始日志和片段计数对应到 checkup-v2.1.csv。QKV 使用 Verilator。DN 在 P2C 使用 Verilator，在 A13 使用 Icarus 四态，A13 的 Verilator 数值差异保留在归档。两壳的 DN 夹具 AXI 并发口径不同。
