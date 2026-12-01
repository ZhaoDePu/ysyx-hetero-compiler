"""Attribute the prior Phase 23 W4-Full VC estimate and model two RTL changes."""

import argparse
import csv
from fractions import Fraction
from pathlib import Path

from tools.c23_qwen15b import G, H, I, LAYERS, PROJECTS, V
from tools.c23_qwen15b_plan import CLOCK, V13_PREFILL, evaluate_time

WEIGHT_BYTES = 868_257_792
V13_LONG_VC = 42_340_785
BASE_MAC = 24 * (2 * 896**2 + 2 * 896 * 128 + 3 * 896 * 4864) + V * 896 + 22 * 2 * 896 * 4864
MODEL_MAC = LAYERS * sum(n * k for _, n, k, _ in PROJECTS) + V * H
CYCLE_MS = Fraction(1000, CLOCK)


def share(total, count, i):
    """Distribute fractional cycles while preserving the integer total."""
    return round(total * (i + 1) / count) - round(total * i / count)


def account(ctx):
    # Q8/RoPE local estimates are calibrated against the 0.5B published
    # board-RTL microbench. Those busy proxies include small setup/transfer
    # overhead. The remaining historical context-1 budget goes to Op14.
    rms = Fraction(7024 * H, 896)
    swiglu = Fraction(71_714 * I, 4864)
    rope = Fraction(4792 * H, 896)
    # Use the historical aggregate context slope. Add one position for the
    # origin, carving it from historical context-1 VC rather than adding it.
    gqa = Fraction((V13_LONG_VC - V13_PREFILL['vc']) * H, 2047 * 24 * 896) * ctx
    total = (V13_PREFILL['vc'] * Fraction(MODEL_MAC, BASE_MAC) + (ctx - 1) * gqa / ctx * LAYERS)
    projection_budget = total - rms * (2 * LAYERS + 1) - (swiglu + rope + gqa) * LAYERS
    # Each ordinary group alternates independent dot/scale requests. Count an
    # additional 12 cycles per eight-column vector for prologue/drain/finalize,
    # one for bias, and one for ranked retirement. These are attribution weights.
    def op14_weight(n, k, extra=0):
        return (n // 8) * (k // G * 2 + 12 + extra)

    projection_rows = [(name, op14_weight(n, k, int(bias))) for name, n, k, bias in PROJECTS]
    head_weight = op14_weight(V, H, 1)
    per_unit = projection_budget / (sum(weight for _, weight in projection_rows) * LAYERS + head_weight)
    costs = [(name, 'Op14', weight * per_unit) for name, weight in projection_rows]
    costs += [('rms_input', 'Op15', rms), ('rms_ffn', 'Op15', rms), ('swiglu', 'Op15', swiglu),
              ('rope_kv8', 'Op15', rope), ('gqa_two_pass', 'Op15', gqa)]
    rows = [(layer, op, engine, share(cycles * LAYERS, LAYERS, layer))
            for layer in range(LAYERS) for op, engine, cycles in costs]
    rows += [('head', 'rms_final', 'Op15', round(rms)),
             ('head', 'lm_head_and_top1', 'Op14', round(total) - round(rms) - sum(row[3] for row in rows))]
    assert min(row[3] for row in rows) > 0
    assert abs(round(total) * float(CYCLE_MS) - evaluate_time(WEIGHT_BYTES, ctx, 3, 8)['vc_ms']) < .001
    return rows


def scenarios(ctx, rows):
    op14 = sum(cycles for _, _, engine, cycles in rows if engine == 'Op14') * float(CYCLE_MS)
    other = sum(cycles for _, _, engine, cycles in rows if engine == 'Op15') * float(CYCLE_MS)
    for name, ports, fold, ratio_range, tc_overlap in (
        ('v13-dual', 2, 1, (1, 1), (0, 0)),
        ('p23-triple-4x', 3, 4, (1, 1), (0, 0)),
        ('p23-triple-8x', 3, 8, (1, 1), (0, 0)),
        ('p23-8x-independent-issue', 3, 8, (1, 1), (.65, .90)),
        ('p23-8x-independent-issue-and-op14-x2', 3, 8, (1.75, 2), (.65, .90)),
    ):
        base = evaluate_time(WEIGHT_BYTES, ctx, ports, fold)
        result = {'context': ctx, 'scenario': name, 'ports': ports, 'fold': fold,
                  'tc_ms': base['tc_ms'], 'mover_peak_ms': base['ideal_mover_ms']}
        for i, (bound, eff, exposed, fixed) in enumerate((('slow', .80, .35, 15), ('fast', .94, .15, 6))):
            vc = other + op14 / ratio_range[i]
            covered = min(vc, base['tc_ms']) * tc_overlap[i]
            compute = vc + base['tc_ms'] - covered
            mover = base['ideal_mover_ms'] / eff
            wall = max(mover, compute) + exposed * min(mover, compute) + fixed
            result.update({f'vc_{bound}_ms': round(vc, 3), f'tc_vc_hidden_{bound}_ms': round(covered, 3),
                           f'wall_{bound}_ms': round(wall, 3), f'tok_s_{bound}': round(1000 / wall, 3)})
        yield result


def write(path, rows):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    detail, summary, forecasts = [], [], []
    for ctx in (128, 2048):
        rows = account(ctx)
        aggregate = {}
        for layer, op, engine, cycles in rows:
            detail.append(dict(context=ctx, layer=layer, op=op, engine=engine, modeled_cycles=cycles,
                               modeled_ms=f'{cycles * float(CYCLE_MS):.6f}'))
            aggregate[(op, engine)] = aggregate.get((op, engine), 0) + cycles
        for (op, engine), cycles in aggregate.items():
            summary.append(dict(context=ctx, op=op, engine=engine, modeled_cycles=cycles,
                                modeled_ms=f'{cycles * float(CYCLE_MS):.6f}'))
        forecasts.extend(scenarios(ctx, rows))
    write(args.out / 'p23-vc-by-layer.csv', detail)
    write(args.out / 'p23-vc-breakdown.csv', summary)
    write(args.out / 'p23-vc-scenarios.csv', forecasts)


if __name__ == '__main__':
    main()
