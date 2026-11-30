"""Offline Phase 22 decode plan, never selected by the production runtime."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path

HALF = 1 << 20
PAGE_SIZE = 1 << 18
PAGE = HALF - PAGE_SIZE
IMEM_LIMIT = 1 << 14
CMDQ_LIMIT = 262144
KV_RECORD = 272
KV_PHYSICAL_STRIDE = 288
KV_TILE = 480
VOCAB_SIZE = 151936
VOCAB_PAGE_WORDS = 52000
ARG_BYTES = 32
PATCH_BYTES = ARG_BYTES + 24 * (4 + 4)


@dataclass(frozen=True)
class Region:
    name: str
    start: int
    size: int
    epochs: tuple[str, ...]
    gpu: bool = False

    @property
    def end(self):
        return self.start + self.size


def memory_map():
    result = []
    common = ("layers", "head")
    for half in range(2):
        base = half * HALF
        for name, offset, size in (
            ("activation_and_scales", 0, 4864 + 320),
            ("dot", 0x4000, 76 * 128 * 4),
            ("weight_scale", 0x18000, 76 * 128 * 4),
            ("eq_perm_or_bias", 0x24000, 256 * 8),
            ("projection_q16", 0x28000, 4864 * 4),
            ("weight", 0x30000, 76 * 128 * 64),
        ):
            result.append(Region(f"h{half}.{name}", base + offset, size, common))
        for name, offset, size, epochs in (
            ("runtime_args", 0x8000, ARG_BYTES, common),
            ("vector_a", 0x8400, 4864 * 4, ("layers",)),
            ("vector_b", 0xd000, 4864 * 4, ("layers",)),
            ("vector_q16", 0x11c00, 4864 * 4, ("layers",)),
            ("vector_a8", 0x16800, 4864, common),
            ("a_scale", 0x17b00, 76 * 4, common),
            ("statistics", 0x17c40, 128, ("layers",)),
            ("rope_frequency", 0x17d00, 128, ("layers",)),
            ("kv_staging", 0x18000, KV_TILE * KV_PHYSICAL_STRIDE, ("layers",)),
            ("hidden_residual", 0x3a000, 896 * 4, ("layers",)),
            ("append_record", 0x3ae00, KV_PHYSICAL_STRIDE, ("layers",)),
            ("argmax_page", 0x8400, VOCAB_PAGE_WORDS * 4, ("head",)),
            ("argmax_winners", 0x3b100, 1024 + 16, ("head",)),
            ("lane_stacks", 0x3c000, 64 * 256, common),
        ):
            # vector_a8 and a_scale are overlaid by argmax only after the
            # full vocabulary projection has consumed final RMSNorm output.
            if name in ("vector_a8", "a_scale"):
                epochs = ("layers",)
            result.append(Region(f"h{half}.{name}", base + PAGE + offset, size, epochs, True))
    return result


def validate_map(regions, code_bytes, pc=0x1000):
    if code_bytes <= 0 or code_bytes % 4 or pc < 0 or pc % 4 or pc + code_bytes >= IMEM_LIMIT:
        raise ValueError("invalid instruction image or PC")
    names = set()
    for i, r in enumerate(regions):
        if r.name in names or not r.epochs:
            raise ValueError(f"duplicate or inactive region {r.name}")
        names.add(r.name)
        if r.size <= 0 or r.start < 0 or r.end > 2 * HALF or r.start % 4 or r.size % 4:
            raise ValueError(f"invalid SRAM range {r.name}")
        if r.start // HALF != (r.end - 1) // HALF:
            raise ValueError(f"half boundary: {r.name}")
        if r.gpu and r.start % HALF < PAGE:
            raise ValueError(f"outside G12 GPU_JOB aperture: {r.name}")
        for prior in regions[:i]:
            if r.start < prior.end and prior.start < r.end and set(r.epochs).intersection(prior.epochs):
                raise ValueError(f"SRAM collision: {r.name}/{prior.name}")


@dataclass(frozen=True)
class Job:
    name: str
    engine: str
    read: tuple[str, ...] = ()
    write: tuple[str, ...] = ()
    wait: tuple[int, int] | None = None
    signal: tuple[int, int] | None = None


@dataclass(frozen=True)
class Fence:
    job: str


def validate_queue(commands, regions, epoch="layers"):
    """Verify issue/finish edges, single-engine ownership and slot lifetimes.

    Launch permits an armed wait. Only completion depends on the token, so
    the queue can still issue an independent producer after the waiting job.
    A queue Fence blocks issue and must never precede a required producer.
    """
    active = {r.name: r for r in regions if epoch in r.epochs}
    stages = {}
    signals = {}
    consumers = {}
    phase = [0] * 8
    dependencies = defaultdict(set)
    cursor = None
    blocked = set()
    engines = {}
    for command in commands:
        if isinstance(command, Fence):
            if command.job not in stages:
                raise ValueError(f"fence on unissued job {command.job}")
            blocked.add((command.job, "done"))
            continue
        job = command
        if job.name in stages:
            raise ValueError(f"duplicate job {job.name}")
        if any(name not in active for name in job.read + job.write):
            raise ValueError(f"unknown or inactive SRAM region in {job.name}")
        used = [active[name] for name in job.read + job.write]
        halves = {r.start // HALF for r in used}
        if len(halves) > 1:
            raise ValueError(f"cross-half transfer in {job.name}")
        if job.engine == "SC" and any(not r.gpu for r in used):
            raise ValueError(f"SC access outside its window in {job.name}")
        stages[job.name] = job
        issue, done = (job.name, "issue"), (job.name, "done")
        dependencies[issue].update(blocked)
        if cursor:
            dependencies[issue].add(cursor)
        if job.engine in engines and engines[job.engine] not in blocked:
            raise ValueError(f"engine still owned by {engines[job.engine][0]}")
        engines[job.engine] = done
        dependencies[done].add(issue)
        if job.wait is not None:
            slot, generation = job.wait
            if not 0 <= slot < 8 or generation < 1 or job.wait in consumers:
                raise ValueError(f"invalid or duplicated slot consumer: {job.name}")
            consumers[job.wait] = job.name
            dependencies[(job.name, "consume")].add(issue)
            dependencies[done].add((job.name, "consume"))
        if job.signal is not None:
            slot, generation = job.signal
            if not 0 <= slot < 8 or generation != phase[slot] + 1:
                raise ValueError(f"unexpected slot phase: {job.name}")
            phase[slot] = generation
            signals[job.signal] = job.name
        cursor = issue
    if signals.keys() != consumers.keys():
        raise ValueError(f"orphaned token: {signals.keys() ^ consumers.keys()}")
    for token, producer in signals.items():
        slot, gen = token
        consumer = consumers[token]
        consume = (consumer, "consume")
        dependencies[consume].add((producer, "done"))
        if gen > 1:
            # Latest producer may not publish to a still-READY slot.
            previous = (consumers[(slot, gen - 1)], "consume")
            if previous not in dependencies[(producer, "issue")] and (previous[0], "done") not in dependencies[(producer, "issue")]:
                raise ValueError(f"slot reused without a consumption fence: {producer}")
    followers = defaultdict(set)
    for node, pred in dependencies.items():
        for p in pred:
            followers[p].add(node)
    outstanding = {node: len(pred) for node, pred in dependencies.items()}
    ready = deque(node for node, count in outstanding.items() if count == 0)
    flags = {node: 1 << i for i, node in enumerate(dependencies)}
    ancestors = {}
    while ready:
        node = ready.popleft()
        reaching = 0
        for p in dependencies[node]:
            reaching |= flags[p] | ancestors[p]
        ancestors[node] = reaching
        for child in followers[node]:
            outstanding[child] -= 1
            if outstanding[child] == 0:
                ready.append(child)
    if len(ancestors) != len(dependencies):
        raise ValueError("CMDQ wait cycle creates a deadlock")
    if any((name, "done") not in blocked for name in stages):
        raise ValueError("CMDQ end can precede engine completion")
    # WAR/WAW/RAW require ordering by issue, or by the waited token when
    # the job can only access SRAM after consuming the token.
    live = defaultdict(list)
    for name, job in stages.items():
        start = (name, "consume" if job.wait is not None else "issue")
        for resource in set(job.read + job.write):
            writes = resource in job.write
            for prior, prior_start, prior_writes in live[resource]:
                if (writes or prior_writes) and (not (flags[(prior, "done")] & ancestors[start]) and
                                                not (flags[(name, "done")] & ancestors[prior_start])):
                    raise ValueError(f"unordered SRAM access to {resource}: {prior}/{name}")
            live[resource].append((name, start, writes))
    return {"jobs": len(stages), "fences": len(blocked), "tokens": len(signals),
            "slot_last_phase": [n & 1 for n in phase]}


def build_graph():
    """Lower decoding stages to typed jobs, before firmware descriptor encoding."""
    sequence = []
    phases = [0] * 8
    previous = None

    def add(label, engine, reads=(), writes=()):
        nonlocal previous
        slot = len(sequence) // 2 % 8
        phases[slot] += 1
        signal = (slot, phases[slot])
        job = Job(label, engine, tuple("h0." + r for r in reads),
                  tuple("h0." + r for r in writes), previous, signal)
        sequence.extend((job, Fence(label)))
        previous = signal

    def projection(label, outputs):
        add(label + ".prefetch", "TMA", (), ("weight", "weight_scale", "eq_perm_or_bias"))
        add(label + ".tc", "TC", ("activation_and_scales", "weight"), ("dot",))
        add(label + ".vc_op14", "VC", ("dot", "weight_scale", "eq_perm_or_bias", "activation_and_scales"), ("projection_q16",))
        add(label + ".stage", "TMA", ("projection_q16",), outputs)

    add("input.embed", "SC", (), ("hidden_residual",))
    for layer in range(24):
        p = f"layer{layer:02}"
        add(p + ".rms_and_quant", "SC", ("hidden_residual",), ("vector_a8", "a_scale"))
        add(p + ".quantized_input", "TMA", ("vector_a8", "a_scale"), ("activation_and_scales",))
        for kind, dest in (("q", "vector_a"), ("k", "vector_a"), ("v", "vector_b")):
            projection(p + "." + kind, (dest,))
        add(p + ".load_kv", "TMA", (), ("kv_staging",))
        add(p + ".rope_append_attention", "SC", ("vector_a", "vector_b", "runtime_args", "rope_frequency", "kv_staging"),
            ("kv_staging", "append_record", "vector_a8", "a_scale"))
        add(p + ".commit_kv", "TMA", ("append_record",), ())
        add(p + ".quantized_mix", "TMA", ("vector_a8", "a_scale"), ("activation_and_scales",))
        projection(p + ".o", ("vector_q16",))
        add(p + ".add_attention", "SC", ("hidden_residual", "vector_q16"), ("hidden_residual",))
        add(p + ".post_rms_and_quant", "SC", ("hidden_residual",), ("vector_a8", "a_scale"))
        add(p + ".quantized_ffn_input", "TMA", ("vector_a8", "a_scale"), ("activation_and_scales",))
        projection(p + ".gate", ("vector_a",))
        projection(p + ".up", ("vector_b",))
        add(p + ".swiglu_a8", "SC", ("vector_a", "vector_b"), ("vector_a8", "a_scale"))
        add(p + ".quantized_gateup", "TMA", ("vector_a8", "a_scale"), ("activation_and_scales",))
        projection(p + ".down", ("vector_q16",))
        add(p + ".add_mlp", "SC", ("hidden_residual", "vector_q16"), ("hidden_residual",))
    add("head.rms_and_quant", "SC", ("hidden_residual",), ("vector_a8", "a_scale"))
    add("head.quantized_input", "TMA", ("vector_a8", "a_scale"), ("activation_and_scales",))
    # Drain all SRAM accesses before reusing the G12 page for vocabulary chunks.
    sequence.append(Job("head.epoch_fence", "TMA", wait=previous))
    sequence.append(Fence("head.epoch_fence"))
    return sequence


def head_graph():
    """Three physical G12 pages and one final transfer of the logical token."""
    result = []
    phases = [0] * 8
    pending = None

    def add(label, eng, reads, writes, final=False):
        nonlocal pending
        slot = len(result) // 2 % 8
        phases[slot] += 1
        signal = None if final else (slot, phases[slot])
        result.extend((Job(label, eng, tuple("h0." + x for x in reads),
                           tuple("h0." + x for x in writes), pending, signal), Fence(label)))
        pending = signal

    for i, first in enumerate(range(0, VOCAB_SIZE, VOCAB_PAGE_WORDS)):
        label = f"head.page{i}.first{first}"
        # Each macro covers ceil(page_words / 256) P21A output strips.
        add(label + ".prefetch", "TMA", (), ("weight", "weight_scale"))
        add(label + ".tc", "TC", ("activation_and_scales", "weight"), ("dot",))
        add(label + ".vc_op14", "VC", ("dot", "weight_scale", "activation_and_scales"), ("projection_q16",))
        add(label + ".stage_q16", "TMA", ("projection_q16",), ("argmax_page",))
        add(label + ".kind2", "SC", ("argmax_page", "argmax_winners"), ("argmax_winners",))
    add("head.token_result", "TMA", ("argmax_winners",), (), final=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--code-bytes", type=int, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    regions = memory_map()
    layers, head = build_graph(), head_graph()
    validate_map(regions, args.code_bytes)
    checked = validate_queue(layers, regions)
    head_checked = validate_queue(head, regions, "head")
    with args.baseline.open(newline="") as f:
        points = {int(row["layer"]): int(row["cmdq_commands"]) for row in csv.DictReader(f)
                  if row["config"] == "C21B" and row["pos"] == "1"}
    if points.keys() != {0, 12, 23}:
        raise ValueError("expected C21B decode measurements at L0/L12/L23")
    commands = points[0] + 22 * points[12] + points[23]
    ledger = {"layers": checked, "head": head_checked, "kv_record_bytes": KV_RECORD,
              "kv_physical_stride_bytes": KV_PHYSICAL_STRIDE, "kv_tile_tokens": KV_TILE,
              "runtime_args_bytes": ARG_BYTES, "patch_payload_bytes": PATCH_BYTES,
              "cmdq_limit": CMDQ_LIMIT, "c21b_uncompressed_commands_est": commands,
              "c21b_excess_commands_est": max(0, commands - CMDQ_LIMIT),
              "single_start_hardware_verified": False,
              "phase_reset_before_each_token": True,
              "output_token_logical_bytes": 4,
              "output_token_dma_minimum_aligned_bytes": 32,
              "qkv_projection_vector_a_offset": {"q": 0, "k": 896 * 4},
              "vocab_page_words": [min(VOCAB_PAGE_WORDS, VOCAB_SIZE - i)
                                   for i in range(0, VOCAB_SIZE, VOCAB_PAGE_WORDS)],
              "assumptions": ["same-half SRAM copy or future TMA support",
                              "P22 eight-warp job doorbell and window ownership",
                              "head requires tiled stream/reduction",
                              "fixed-depth KV tiles need PL iteration for arbitrary context"]}
    (args.out_dir / "c22-plan.json").write_text(json.dumps({
        "ledger": ledger, "layers": [asdict(x) for x in layers],
        "head": [asdict(x) for x in head],
    }, indent=2) + "\n")
    with (args.out_dir / "sram-2mib-map.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("name", "start", "end_exclusive", "bytes", "epochs", "gpu"))
        for r in sorted(regions, key=lambda r: r.start):
            writer.writerow((r.name, hex(r.start), hex(r.end), r.size, "|".join(r.epochs), int(r.gpu)))
    print(json.dumps(ledger, indent=2))


if __name__ == "__main__":
    main()
