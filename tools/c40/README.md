# C40 Gen2.2 在冻结 P3-M4 上复跑

C40 严格镜像由 C39 归档 final-08b 和 final-2b 生成。严格模式的宿主机加载器在启动位置 0 前清零整个工作池。NPC 仅在位置 0 选择冷态递推，历史位置使用 C39 保序算术。直接调用 TCM 镜像时同样遵守这个初始化契约。通用保序对照编译省去 C40_COLD，测试相同输入的调度变化。

构建严格 NPC 使用 C37_CONTEXT、C38_TURBO、C39_TURBO、C40_NPC、C40_TICKET_PREFETCH、C40_COLD。SIMD16 使用相同标志但省去 C40_COLD。C40 依赖冻结 P3-M4 的 TCM 模板桥，LBU 仅从配方指针 x3 发射。通用命令的 CONTROL 禁用依赖槽，TC 热路径自行写活跃的两个相对等待槽。

## 数值参考

编译 tools/c40/wave_simd.c 时使用冻结 C99 vc_golden.c 和 gen_vc_sfu.py 生成的头文件，和现有 tools/c32/wave2.c 的编译方式相同。SIMD16 用 tools.c37.model --context-ready 重新生成所有层的黄金和配方，随后依次 tools.c38.schedule、tools.c39.turbo、tools.c40.micro --mode simd16 和 tools.c37.link。严格镜像可对 C39 case 直接执行 tools.c40.micro --mode strict 后链接。

使用 tools/c39/stage.sh 核对签核源码，tools/c39/profile_instrument.py 生成探针。冻结 Tile 用 tools/c39/replay.sh 构建，C38_PROFILE=1 和 C39_VC_TRACE=1 启用采集。非零状态微测使用 tools/c39/vc-tests.sh 和 SIMD16 的 C99 参考。24 层行为运行 tools.c37.behavior --candidate-wave 指定重排版本。

实验的正确性参考和发布精度是独立门槛。前者检查 P3-M4 RTL 对 SIMD16 算术规范逐字节一致，后者比较 SIMD16 和保序版的真实模型生成与 logits。

C40_TICKET_PREFETCH 将当前两条 TC 提交放到年轻的两路 LD 之前。相对等待随 VQ 提交固化，当下银行的旧票据不会被其后的预取改写。
