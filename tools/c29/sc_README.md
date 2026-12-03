# C29 frozen TC and G15D SC projection boundary

The full real Qwen3.5-2B L0 QKV takes the immutable C28 normalized L0 activation
and C26 W4+zp G64 / MXFP4 G32 weights. Each packed B0 and B1 panel contains its
own data. W4 and MXFP4 feed 6,144 and 12,288 actual M=1 F2 jobs through frozen
`a12_tc_job`. The per-case SRAM responder returns one cycle after the external
memory request. Representative Icarus measurements agree with the Verilator
outer Job counts. The complete adapter-output s48 files go directly to the
frozen G15D SC runner. All 6,144 FP32 outputs per format match the archived C28
CPU bytes. Full traces are separate adapter runs with captured boundary bytes.
The candidate scheduling manifests describe the shared-Tile program.

## Arithmetic ABI

- Each token row is three 64-byte lines and 32 packed little-endian signed
  48-bit terms. Two aligned word loads recover each 6-byte value, including
  column 10 crossing a 64-byte boundary.
- TC applies the format's decode, per-group zero point, scale-mantissa
  normalization and signed reference exponent. QKV uses reference exponent
  -2, making the output integers Q16. Round a group term on absolute
  magnitude, with ties away from zero. The SC kernel uses the same K-group
  order, signed-48 saturation after each addition, final signed-32 clamp,
  and ties-to-even FP32 conversion with exponent adjusted by -16.
- Frozen `a12_tc_job` discards the inner overflow signal. A term left-shift
  clip forces the endpoint independently of the current accumulator in
  `a12_tc_scale_mac`; an exact endpoint can instead cancel against prior
  terms. Those cases can have identical packed bytes. The kernel accepts
  clean terms only. The full two QKV captures contain zero clipped terms and
  have maximum absolute terms 159,855 and 144,560, respectively. General
  launches require a valid numerical proof or an additional clip channel or
  recomputation. C99 tests distinguish the lost-flag case on both signs.
- The measured G15D adversarial pass exercises ordinary signed-48 endpoint
  clamping followed by opposing terms, zero, negative Q16, and FP32 rounding
  ties. It uses clean-term input with real packed crossing lanes.

## Shared SRAM and descriptors

`sc_plan.py` restricts TC reads to the existing Banks 1/2 and admits TC result
writes only to the declared Bank-3 SC arena. C27 relative waits protect
32-column stripes in two slots. For each slot, offset 0 is a 64 B group-count
header, offset 64 holds group-major packed partials, and offset 0x4000 holds
128 B of aligned FP32 output. Read groups and wraparound activation-scale
relocations follow C29's actual 64 KiB TMA blocks. Between emitted firmware
batches, the host waits for clean completion. The Bank-3 layout and pending
partial terms persist between these launches.

The W4 candidate emits 7,140 PUSH records across 53 launch batches
(6,144 TC + 192 SC + 612 LD + 192 ST). The maximum TCM batch is 137 records,
including the local cleanup fence. MXFP4 emits 13,327 PUSH records across
58 batches, with at most 233 records. Batch STARTs and local TCM fences are
reported separately from accepted VQ PUSH counts. Current batch images retain
the existing RV32E 64 B record ABI so they can be replayed with either
compatible generic image code.

## Reproduction

`sc_replay.sh` consumes read-only frozen Wave4/G15D directories, C26/C28
archives and a RISC-V binutils toolchain with its child-local host libraries.
It compiles lightweight fixtures with one simulation at a time. Its optional
stream fixture is the 32 KiB dense and 64 KiB independently padded real B0/B1
pair. Expansion is a local SRAM operation. Count logical bytes, transport
beats, and physical external DDR traffic separately.
