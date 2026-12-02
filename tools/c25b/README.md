# C25B Stage 0 split-PV candidate

This package targets the unchanged Stage 0 dual TC and Wave 2B VC. The
integrated VQ, scratch arbitration and V-vector reuse are Wave 4 work.
The original C25 firmware and qwen control paths remain the default.

## Arithmetic and layout

For each 128-token block, form nonnegative binary32 gains from the Q24
un-normalized softmax coefficients times the unsigned Q16.16 KV8 V scale.
Choose a power-of-two unit from the block maximum. Use its exponent minus
15, increasing by one if round-to-even would produce 65536 at the maximum.
A zero block can skip both TC jobs. Retain the full denominator across
blocks. Generate unsigned two-byte codes RNE(gain / unit).

- TC signed activation streams are h = (q >> 8) - 128 and l =
  (q & 255) - 128. V is the unchanged signed INT8 operand.
- Set Wave 1 INT8 format on both engines. Use the same slot and common
  reference exponent 14. Stream the high plane first with A E8M0=135,
  weight E8M0=127, first_group=1. Stream the low plane with both E8M0=127
  and last_group=1. This returns 256*dot(h,V) + dot(l,V) in signed s48.
  No intermediate rounding or saturation occurs for these exponents.
- Add 32896*sum(V) per KV head, block, and output channel. The sum fits
  s16. It can be maintained on KV append and reused by each of the six
  associated query heads. It costs 2 B per 128 retained V codes.
- The corrected block dot fits s32. Even q=65535,V=-128 on all 128
  positions needs only magnitude 1,073,725,440. Multiply it by the block
  unit, merge blocks and divide by the original softmax denominator
  before rounding to Q16.16. The nonpositive limb bias and the padding
  convention are part of the contract. A zero-gain padded position must
  also have zero V or be included in sum(V) with the same values.
- VC split microcode consumes 16 FP32 gains per vector and stores one
  signed high lane word and one low-byte lane word per input. The TMA or
  SRAM adapter must compact the low bytes into the TC A layout. The
  correction macro consumes sign-extended s32 raw and s16 sums. The
  Stage 0 Bench clocks excludes that adapter and final dequantization.

## Replay

```text
python -B <kit>/check_kit.py <kit>
bash <kit>/replay_rtl.sh <frozen-stage0-directory> <kit> <scratch>
sha256sum -c SHA256SUMS.txt
```

C25B CSVs report software quality, fixed-context PV error, draft sweeps
and cycle-model results. The 27B shape model uses assumed MTP delivery
and has no 27B checkpoint or board measurements.
