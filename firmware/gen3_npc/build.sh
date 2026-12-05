#!/bin/sh
set -eu
base=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
out=$1
clang_prefix=${RISCV_PREFIX:-riscv64-linux-gnu}
mkdir -p "$out"
"$clang_prefix-gcc" -Os -g0 -ffreestanding -fno-pic -fno-pie -mno-relax -fno-stack-protector \
  -fno-delete-null-pointer-checks -ffunction-sections -fdata-sections -fstack-usage \
  -std=c99 -Wall -Wextra -Werror -march=rv32e -mabi=ilp32e -c "$base/npc.c" -o "$out/npc.o"
"$clang_prefix-gcc" -nostdlib -no-pie -mno-relax -march=rv32e -mabi=ilp32e \
  -Wl,--build-id=none,-T,"$base/link.ld",-Map,"$out/npc.map" "$base/entry.S" "$out/npc.o" -o "$out/npc.elf"
"$clang_prefix-objcopy" -O binary "$out/npc.elf" "$out/npc.bin"
"$clang_prefix-size" -A "$out/npc.elf" > "$out/sections.txt"
"${READELF:-readelf}" -h -A "$out/npc.elf" > "$out/readelf.txt"
"$clang_prefix-objdump" -d "$out/npc.elf" > "$out/disassembly.txt"
