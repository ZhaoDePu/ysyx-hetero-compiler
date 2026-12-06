#!/bin/sh
set -eu
export LC_ALL=C
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
out=$(realpath -m "$1")
cross=${CC_AARCH64:-/opt/Xilinx/SDK/2018.3/gnu/aarch64/lin/aarch64-linux/bin/aarch64-linux-gnu-gcc}
mkdir -p "$out"
cd "$root"
build() {
    compiler=$1
    target=$2
    shift 2
    "$compiler" -std=c99 -O2 -ffp-contract=off -Wall -Wextra -Werror \
        -ffunction-sections -Wl,--gc-sections "$@" \
        runtime/gen3_chat/main.c runtime/gen3_chat/chat.c runtime/gen3_chat/bpe.c \
        runtime/gen3_v32/board.c runtime/gen3_v32/pfx.c runtime/gen3/host.c -o "$out/$target"
}
build "${CC:-cc}" gen3-chat-x86-64
build "$cross" gen3-chat-aarch64
build "${CC:-cc}" gen3-chat-asan -O1 -no-pie -fno-omit-frame-pointer -fsanitize=address,undefined
build "${CC:-cc}" gen3-chat-oracle -DCHAT_TEST_BACKEND
readelf -h "$out/gen3-chat-aarch64" | grep AArch64
test "$(readelf -d "$out/gen3-chat-aarch64" | awk '/NEEDED/{print $NF}')" = '[libc.so.6]'
