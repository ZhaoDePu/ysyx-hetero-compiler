# Phase C22 runtime candidate

This branch targets Phase 22A `a6f067be40d55310ee73814f263d1191c39b6e5a`
and Phase 22B `d57fb70f7dc55278e4fa96ee11a779371f3e3e15`. The routed
board bitstream and the matching HP3 PS configuration are separate handoffs.

## Compatibility and selection

Read `CAP_FLAGS` only after the existing extension-version probe. The
legacy ABI and CAP gates remain unchanged. `0x1ff` takes the existing
v11 path, `0x3ff` takes the v12 P21A path. The new paths require their
individual capability bits:

- bit 10 enables opcode 8 LINK. A linked plan owns a bounded, 32 B aligned
  DDR arena and one GPU image. Every intermediate segment ends with LINK;
  terminal IDLE and END apply to the entire submission. LINK execution is
  refused on an older HAL and resident bytes cannot be started through a
  different HAL/session. The command fetch may read alignment padding.
- bit 11 enables Op 14 streaming Top-1 for token-only chat. All 151,936
  scores are reduced on PL. The standalone encoder exposes 1/4/8-word
  mailboxes. Chat uses an aligned 32 B record containing both picks to
  preserve its stop-token policy. `--dump-logits` and verify consume
  real logits and retain the full-readback route.
- bit 12 enables Op 15 Q8. On Phase 22A with this test capability,
  `YSYX_P22_Q8=1` opts in to RMSNorm/SwiGLU. Phase 22B token-only chat
  uses these operations together with the attention path.
- Phase 22B requires all bits 10–14 with the P21A epilogue. The linker,
  compact DDR KV8, two-pass RoPE/GQA/G64 and the HP3 attention lane are
  enabled for token-only mode. `YSYX_P22_B=0` returns to pre-B allocation
  and attention while retaining the individually available LINK/Top-1.
- `YSYX_P22_TRI_WEIGHTS=1` requests the three-port weight experiment on
  Phase 22B. A separate DDR rectangle per lane holds a contiguous group-row
  interval, with correct original weight stride and dense scratch stride.
  The batch has exclusive SRAM ownership. It exits before TC starts.
  Dual-port pipelined weight prefetch is the default.

The P22A wire is one 8 B instruction, with a 19-bit target count and
absolute DDR address. It supersedes the golden-contract P22L header
proposal. The 512 MiB plan retains the original 524,288 B guard.
The 320,978-word demonstration fits two segments with 311,648 B to spare,
including aligned fetch padding. `runtime_layout.py` regenerates the
ledger from the Step 16D input.

## Runtime memory and scheduling

The Phase 22B session places 24 × 2,048 × 272 B of packed KV8 between the
immutable model allocation and 2 MiB of Eq/Perm metadata. Its active work
ring is 1 MiB. A 768 KiB rolling command arena is retained for large
uncached plans; immutable plans allocate down from the common guard.
The 320,978-word single-START demonstration validates LINK and capacity
independently of the current model's staged per-layer submissions.

A new even token zeros its inactive peer in a corresponding 544 B DDR
pair. An odd token loads the pair, updates its own record on PL and
writes the full pair while preserving the even position. Two-pass GQA
visits 480-token tiles in order. If the whole valid prefix fits in
the remaining SRAM, it stays resident across both passes and all
14 Q heads. Larger contexts use HP3 tile rereads. The value pass uses
the same key-pass partition and only its last tile writes the result.

This candidate still stages projection/intermediate results through
the existing host buffers. It does not claim an end-to-end single START
or measured board throughput. Current hardware reserves the scratchpad
during a three-port batch; overlapping such a batch with compute is
not valid. These ownership rules are why the three-port weight path is
an opt-in performance experiment.

## Tests

`make -C runtime c22-check` covers wire fields, capability/owner/arena
rejects, rank continuity, Q8 extents, GQA pass order and three-port
regions. `runtime/p22_contract/replay_p22a.sh` drives actual compiler
commands against either pinned Verilator model. Set
`P22_RTL_REVISION=d57fb70f7dc55278e4fa96ee11a779371f3e3e15` for B;
the default is A. Golden fixture input comes from the C22A contract.
Use `tri`, `rope 0`, `rope 1`, `gqa CASE` and
`gqa-resident CASE` on B.

`c12_qwen_rtl` accepts the S3-H2 image and token IDs. Use
`YSYX_C22_TEST_TOP=1` to request the token-only path and compare both
picks to dense C99 logits. `YSYX_C22_TEST_FULL=1` selects all 24
layers in addition to the optional head. Existing tests without these
variables continue to compare full logit bytes.
