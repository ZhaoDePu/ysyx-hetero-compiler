# C39 严格优化复跑

在远端专属临时目录工作。以 C38 归档中已装配的 `ticket-08b` 和 `ticket-2b` 为输入，保持模型权重和所有 Wave2-C99 黄金文件。P3-M4 的签核 Tile 清单和 A14 基础交接是仿真源输入。

```sh
bash tools/c39/stage.sh "$fpga_repository" "$a14_handoff" "$p3_m4/staged-tile.sha256" "$private/sources"
mkdir "$private/probes"
python3 -m tools.c39.profile_instrument tools/c37 "$private/probes"

clang --target=riscv32 -march=rv32e -mabi=ilp32e \
  -DC37_CONTEXT -DC38_TURBO -DC39_TURBO -c tools/c37/npc.S -o "$private/c39.o"
python3 -m tools.c39.turbo "$c38/ticket-08b" "$private/0.8B"
python3 -m tools.c37.link "$private/c39.o" "$private/0.8B" --base 0x40000000 --span 0x20000000
C39_PROBES="$private/probes" C38_PROFILE=1 C39_VC_TRACE=1 \
  bash tools/c39/replay.sh "$private/sources/stage" "$private/sources/extras" \
    "$p3_m4/staged-tile.sha256" "$private/0.8B" "$weights" 0x40000000 "$private/rtl-build"
```

2B 用 `ticket-2b`、其对应权重，以及 `--base 0x800000000 --span 0x60000000`。运行器用 80 周期模拟 DDR 回包。直接使用 build 目录的 `obj/Vstage_tb` 可以在同一冻结夹具下复跑多个输入。探针复打 L0 时编译加 `-DC38_L0_PROBE`、运行设 `C38_L0_PROBE=1`。ctx=128 用 C38 的 `ticket-ctx128`、编译加 `-DC37_L3_PROBE`、运行设 `C37_L3_PROBE=1` 及 `--pos 127`。

`python3 -m tools.c39.checkup C37_ARCHIVE C38_ARCHIVE C39_ARCHIVE` 汇总拍数。RTL 完整首步发送层隐藏态和持久状态到波形旁路核验器，C99 多步回归采用执行真实链接镜像并对层函数作 Wave2 细化的执行器。
