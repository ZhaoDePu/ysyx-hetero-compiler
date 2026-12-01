"""Extract single-START replay counters and compare them with the frozen C22B CSV."""

import argparse
import csv
import re
from pathlib import Path

CLOCK_MHZ = 200
PAIR = re.compile(r"(\w+)=([0-9]+)(?=\s|$)")


def read_rtl(path):
    stages = {}
    step = None
    for line in path.read_text().splitlines():
        values = {k: int(v) for k, v in PAIR.findall(line)}
        if line.startswith('C22_MARK '):
            stages[values['stage']] = values
        if line.startswith('C12_STEP '):
            step = values
            step['phase'] = re.search(r'\bphase=(\w+)', line)[1]
            step['case'] = 'seeded-2048' if step['pos'] == 2047 else (
                'prefill' if step['phase'] == 'prefill' else f"decode-{step['pos']}")
        if line.startswith('C20_PS_IO ') and step:
            step.update(values)
        if line.startswith('C21B_HW ') and step:
            step.update(values)
            yield step, stages
            step, stages = None, {}


def interval(stages, first, end, name):
    if first not in stages or end not in stages:
        return None
    return stages[end][name] - stages[first][name]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('candidate', type=Path, nargs='+')
    args = p.parse_args()
    with args.baseline.open(newline='') as handle:
        baseline = {row['case']: row for row in csv.DictReader(handle)}
    rows, layers = [], []
    for path in args.candidate:
        for step, phases in read_rtl(path):
            old = baseline[step['case']]
            wall = step['wall']
            rows.append(dict(case=step['case'], pos=step['pos'], next_token=step['next'],
                             c22b_wall_cycles=old['wall_cycles'], c22c_wall_cycles=wall,
                             saved_cycles=int(old['wall_cycles']) - wall,
                             ms_200mhz=f'{wall / (CLOCK_MHZ * 1000):.6f}',
                             pl_tok_s=f'{CLOCK_MHZ * 1e6 / wall:.6f}',
                             c22b_tc=old['tc'], c22c_tc=step['tc'], c22b_vc=old['vc'], c22c_vc=step['vc'],
                             c22b_gpu=old['gpu'], c22c_gpu=step['gpu'], c22b_dma=old['dma'], c22c_dma=step['dma'],
                             c22c_compute_dma_overlap=step['overlap'], c22c_tma_tc_vc_overlap=step['tma_npu_overlap'],
                             c22b_axi_bytes=old['axi'], c22c_axi_bytes=step['bus_bytes'],
                             c22c_hp1_bytes=step['hp1_bytes'], starts=step['cmdq_batches'],
                             cmdq_commands=step['cmdq_commands'], cmdq_written=step['decode_upload_bytes'],
                             d2h=step['d2h'], layer_hidden_checked_bytes=step['hidden'],
                             layer_kv_checked_bytes=step['cache'], error=step['error'],
                             slverr=step['slverr'], invalid_dma=step['invalid_dma']))
            ranges = [('L0', 0, 1, 'l0'), ('L12', 12, 13, 'l12'), ('L23+Head', 23, 25, 'l23_head')]
            for label, first, end, old_key in ranges:
                metrics = {key: interval(phases, first, end, key) for key in
                           ('tick', 'tc', 'vc', 'gpu', 'dma_busy', 'overlap', 'bus_bytes', 'hp3_read', 'hp3_write')}
                layers.append(dict(case=step['case'], layer=label, c22b_wall_cycles=old[old_key], **metrics))
    for name, records in (('c22c-full.csv', rows), ('c22c-selected-layers.csv', layers)):
        if records:
            with (args.output / name).open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=records[0])
                writer.writeheader()
                writer.writerows(records)


if __name__ == '__main__':
    main()
