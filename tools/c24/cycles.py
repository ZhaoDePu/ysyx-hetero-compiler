"""Gen2 cycle and buffer ledger. Values are modeled from the frozen architecture."""
import argparse
from math import ceil
from pathlib import Path

from tools.c23_qwen15b import G, H, LAYERS, PROJECTS, V
from tools.c23_vc_bottleneck import account, scenarios, WEIGHT_BYTES
from tools.c24.attention import table

STATE = 144 * 2**20
WEIGHTS = 16_380_000_000 - 2 * STATE - 2**30
WEIGHT_BYTES_PER_COEFFICIENT = 0.54  # W4, G64 scales and zero points; proxy
AXI_BEAT = 64
Q_HEADS = 24  # explicit workload shape assumption
D = 256
CLOCKS = (501, 705)

def tile_trace(mesh, model, m, ctx, mhz, dn_passes, exposed, fold):
    """Barrier at every layer. Estimate overlap of VC work with in-layer movement/TC."""
    bw = min((109.2 if mesh == 4 else 163.8) * 1e9, mesh * AXI_BEAT * mhz * 1e6)
    wall = 0
    pure = model.startswith("gqa-27b")
    qheads = Q_HEADS * 2 if pure else Q_HEADS
    kv_heads = 8 if model == "gqa-27b" else 4
    for layer in range(64):
        attention = pure or layer % 4 == 3
        weights = WEIGHTS * (layer + 1) // 64 - WEIGHTS * layer // 64
        kv = (
            2 * kv_heads * D * (ctx + m) + 2 * kv_heads * 4 * (ctx + m)
            if attention else 0
        )
        state = 0 if attention else (2 * STATE // 48)
        dram = ceil((weights + kv + state) * mhz * 1e6 / bw)
        # Broadcast across M rows. Two arrays, 32 outputs total, DOT4.
        coefficients = weights / WEIGHT_BYTES_PER_COEFFICIENT
        tc_dot = ceil(coefficients / (mesh * fold * 128))
        tc_scale = ceil(coefficients * m / (G * mesh * 16))
        tc = max(tc_dot, tc_scale)
        attn_tc = ceil(2 * qheads * D * ctx / (mesh * fold * 128)) if attention else 0
        # 4 vector passes = u reduction, alpha scale, update FMA, o reduction.
        # Add separate norms/convolution and explicit row fill/drain estimates.
        dn = (ceil(STATE / (48 * 4 * mesh * 16)) * dn_passes +
              ceil(48 * (D * 32 + 2 * D) / (mesh * 16))) * m if not attention else 0
        vc_gqa = ceil((qheads * ctx * 4 + qheads * D * 4) * m / (mesh * 16)) if attention else 0
        state_dram = ceil(state * mhz * 1e6 / bw)
        # Keep the state-ready prefix outside the eligible overlap window.
        base = max(tc + attn_tc, dram)
        eligible = max(0, base - state_dram)
        hidden = min(dn, int(eligible * exposed))
        visible = dn - hidden
        # Additional low-volume arithmetic shares the VC with DN, and the attention
        # softmax/accumulate is budgeted as a separate dependency here.
        gqa_visible = max(0, vc_gqa - max(0, dram - tc - attn_tc))
        end = wall + base + visible + gqa_visible
        for tile in range(mesh):
            yield dict(model=model, tiles=mesh, tile=tile, clock_mhz=mhz, ctx=ctx,
                       batch=m, fold=fold, dn_vector_passes=dn_passes, overlap_credit=exposed,
                       layer=layer, mode="gqa" if attention else "dn",
                       begin_cycle=wall, end_cycle=end, tc_cycles=tc+attn_tc, dram_cycles=dram,
                       tc_dot_cycles=tc_dot, tc_scale_cycles=tc_scale,
                       vc_dn_cycles=dn, vc_dn_hidden=hidden, vc_dn_exposed=visible,
                       vc_gqa_cycles=vc_gqa, vc_gqa_exposed=gqa_visible,
                       weight_B_tile=ceil(weights/mesh), kv_B_tile=ceil(kv/mesh),
                       state_rw_B_tile=ceil(state/mesh),
                       weight_B_system=weights, kv_B_system=kv, state_rw_B_system=state)
        wall = end

def package_model():
    rows, trace = [], []
    for model in ("qwen35-27b-shape", "gqa-27b", "gqa-27b-kv4"):
        for mesh in (4, 8):
            for mhz in CLOCKS:
                for ctx in (2048, 8192, 32768):
                    for m in (1, 4):
                        for fold in (1, 2):
                            for bound, passes, credit in (
                                ("no-overlap", 4, 0.0), ("ports-ok", 4, 0.15),
                                ("port-contention", 6, 0.05),
                            ):
                                layer = list(tile_trace(mesh, model, m, ctx, mhz, passes, credit, fold))
                                for x in layer:
                                    x["scenario"] = bound
                                trace.extend(layer)
                                rep = layer[::mesh]
                                wall = rep[-1]["end_cycle"]
                                exposed = sum(x["vc_dn_exposed"] for x in rep)
                                rows.append(dict(model=model, tiles=mesh, clock_mhz=mhz, ctx=ctx,
                                                 batch=m, fold=fold, scenario=bound, wall_cycles=wall,
                                                 wall_ms=wall/(mhz*1000), dn_raw_cycles=sum(x["vc_dn_cycles"] for x in rep),
                                                 dn_exposed_cycles=exposed, dn_exposed_pct=100*exposed/wall,
                                                 total_ddr_B=sum(x["weight_B_system"]+x["kv_B_system"]+
                                                                 x["state_rw_B_system"] for x in rep),
                                                 greedy_native_tok_s=(mhz*1e6/wall if m == 1 else ""),
                                                 tau_needed_for_15=15*wall/(mhz*1e6),
                                                 kv_scale_bytes_included=True,
                                                 min_dram_ms=sum(x["dram_cycles"] for x in rep)/(mhz*1000)))
    return rows, trace

def op14():
    shapes = [(i, name, n, k, bias) for i in range(LAYERS) for name,n,k,bias in PROJECTS]
    shapes.append(("head", "lm_head_and_top1", V, H, False))
    history = {(i, name): c for i, name, engine, c in account(128) if engine == "Op14"}
    detail, rows = [], []
    for m in (1, 4, 8):
        for clk in (200, *CLOCKS):
            for fold in (1, 2):
                tails = [0, 0]
                no_tile_overlap_cycles = 0
                for layer, name, n, k, bias in shapes:
                    k_groups = k // G
                    cols = 128 if name.endswith("down_proj") else 256
                    # Fused non-final groups occupy MAC service under array handoffs.
                    tiles = ceil(n/cols)
                    scale_macs = n*k_groups*m
                    mac_cycles = ceil(scale_macs/16)
                    compute = ceil(n*k/(fold*128))
                    last_tile = n - cols * (tiles - 1)
                    terminal = ceil(last_tile*m/16)
                    # Per-tile setup affects only the final group if retirement can overlap.
                    exposure = [terminal, terminal + max(0, mac_cycles-compute)]
                    tails = [x+y for x,y in zip(tails, exposure)]
                    no_tile_overlap_cycles += ceil(n*m/16)
                    bytes_partials = n * k_groups * 4 * m
                    # One weight scale per group/output. Activation scales broadcast per row.
                    common_scale_B = n*k_groups*4
                    common_activation_B = m*k_groups*4*tiles
                    output_B = n*m*4
                    detail.append(dict(layer=layer, op=name, m=m, mhz=clk, fold=fold,
                                       old_vc_cycles_calibrated_v13=history[layer,name],
                                       tc_compute_cycles=compute, tc_scale_service_cycles=mac_cycles,
                                       tc_extra_tail_floor=exposure[0], tc_extra_tail_with_service_backlog=exposure[1],
                                       no_tile_drain_overlap_cycles=ceil(n*m/16),
                                       partial_write_B_removed=bytes_partials, partial_read_B_removed=bytes_partials,
                                       scale_read_B_both=common_scale_B+common_activation_B, output_write_B_both=output_B,
                                       bias_read_B_both=4*n if bias else 0,
                                       old_partial_peak_B=(cols*k_groups*4*m if not name.endswith("down_proj") else 128*k_groups*4*m),
                                       fused_accum_visible_peak_B=2*cols*4*m,
                                       fused_double_s48_internal_B=2*6*cols*m))
                baseline = next(x for x in scenarios(128, account(128))
                                if x["scenario"] == "p23-triple-8x")
                op14ms = sum(history.values()) / 200_000
                remaining_vc_ms = 125.232 - op14ms
                # Compare FPGA Phase23 at the same mover/compute hypothesis. F=1/2 here
                # describes Gen2 tests, not the FPGA 8x K-Folding configuration.
                if (m, clk, fold) == (1,200,1):
                    tc_fpga_8fold = sum(ceil(n*k/(8*128)) for _,_,n,k,_ in shapes)
                    upper_8fold = sum(
                        max(0, ceil(n*(k//G)/16)-ceil(n*k/(8*128)))
                        for _,_,n,k,_ in shapes
                    ) + tails[0]
                    mover = baseline["mover_peak_ms"]
                    compute = remaining_vc_ms + tc_fpga_8fold / 200_000
                    rows.append(dict(target="fpga-v14-three-port-8x", m=m, mhz=clk, fold=8,
                                     old_wall_low_ms=baseline["wall_fast_ms"], old_wall_high_ms=baseline["wall_slow_ms"],
                                     tail_low_ms=tails[0]/200_000, tail_high_ms=upper_8fold/200_000,
                                     tail_no_tile_overlap_ms=no_tile_overlap_cycles/200_000,
                                     wall_low_ms=max(mover/.94,compute+tails[0]/200_000)+.15*min(mover/.94,compute)+6,
                                     wall_high_ms=max(mover/.80,compute+upper_8fold/200_000)+.35*min(mover/.80,compute)+15))
                if clk != 200:
                    rows.append(dict(target="gen2-tc-scale-mac", m=m, mhz=clk, fold=fold,
                                     tail_low_ms=tails[0]/(clk*1000), tail_high_ms=tails[1]/(clk*1000)))
    return rows, detail

def cold_prefill():
    # Batches of 16 with M x F <= 16. This counts mask work at the midpoint of
    # each block and assumes no extra draft or host round trips.
    for model in ("qwen35-27b-shape", "gqa-27b", "gqa-27b-kv4"):
        for mesh in (4, 8):
            for mhz in CLOCKS:
                total = 0
                for begin in range(0, 2048, 16):
                    rep = list(tile_trace(mesh, model, 16, begin + 8, mhz, 4, .15, 1))
                    total += rep[-1]["end_cycle"]
                yield dict(model=model, tiles=mesh, clock_mhz=mhz, m=16, prompt_tokens=2048,
                           modeled_ttft_cycles=total, modeled_ttft_ms=total/(mhz*1000))

def port_sensitivity():
    for mesh in (4, 8):
        for m in (1, 4):
            for bits in (16, 32):
                for operands in (1, 2, 3):
                    for packed in (False, True):
                        # Sub-bank packing is a physical layout assumption, not
                        # another read from one 1R1W bank at a new address.
                        reads = ceil(16*operands*bits/512) if packed else operands
                        need = reads + 1  # TC operand read, A broadcast separately.
                        yield dict(tiles=mesh,m=m,vc_operand_bits=bits,vc_operands=operands,
                                   packed_same_address=int(packed),vc_rd_groups_per_cycle=reads,
                                   tc_rd_groups_per_cycle=1,combined_group_reads=need,
                                   groups_free_for_other_reads=max(0,4-need),
                                   vc_min_ii_if_only_two_groups=ceil(reads/2),
                                   vc_write_groups_per_cycle=1,tma_write_groups_per_cycle=1,
                                   tc_vc_rd_fit_4_groups=int(need<=4),
                                   double_buffer_B=2*128*4,row_state_B=128*4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary, trace = package_model()
    table(args.out/"tile-summary.csv",summary)
    table(args.out/"tile-trace.csv",trace)
    table(args.out/"sram-port-sensitivity.csv",list(port_sensitivity()))
    table(args.out/"cold-prefill.csv",list(cold_prefill()))
    projection, ledger = op14()
    table(args.out/"op14-summary.csv",projection)
    table(args.out/"op14-layer-trace.csv",ledger)

if __name__ == "__main__":
    main()
