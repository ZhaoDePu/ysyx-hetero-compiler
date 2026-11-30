"""Propose and check the P22 reserved-pool layout and descriptor chain."""

import argparse
import csv
import json
import struct
from dataclasses import asdict, dataclass
from pathlib import Path

BASE = 0x40000000
SIZE = 512 << 20
GUARD = 512 << 10
LIMIT = 262144
WORDS = 320978
KV_BYTES = 24 * 2048 * 272
HEADER = struct.Struct("<4sHHIIQQI24sI")
PORTS = (0, 1, 3)


@dataclass(frozen=True)
class Span:
    name: str
    offset: int
    size: int

    @property
    def end(self):
        return self.offset + self.size


def align(n, a):
    return (n + a - 1) & -a


def layout(model_bytes):
    spans = [Span("model", 0, model_bytes)]
    for name, size in (
        ("kv8", KV_BYTES),
        ("eq_perm", 2 << 20),
        ("work", 1 << 20),
        ("link_headers", 2 * HEADER.size),
        ("cmdq0", LIMIT * 8),
        ("cmdq1", (WORDS - LIMIT) * 8),
    ):
        # Header and command arrays only require 64 B alignment.
        at = align(spans[-1].end, 4096 if name in ("kv8", "eq_perm", "work") else 64)
        spans.append(Span(name, at, size))
    start = spans[-1].end
    spans += [Span("unallocated", start, SIZE - GUARD - start),
              Span("tail_guard", SIZE - GUARD, GUARD)]
    validate_spans(spans)
    return spans


def validate_spans(spans):
    end = 0
    for span in spans:
        if span.offset < end or span.size <= 0 or span.end > SIZE:
            raise ValueError(f"invalid extent: {span.name}")
        end = span.end
    if end != SIZE:
        raise ValueError("layout does not end at the DMA pool boundary")


def crc32c(data):
    """CRC-32C/Castagnoli, reflected 0x82f63b78, init/xor-out all ones."""
    v = 0xffffffff
    for byte in data:
        v ^= byte
        for _ in range(8):
            v = (v >> 1) ^ (0x82f63b78 if v & 1 else 0)
    return v ^ 0xffffffff


def link_header(count, commands, next_link, seq):
    h = HEADER.pack(b"P22L", 1, HEADER.size, int(not next_link), count, commands,
                    next_link, seq, bytes(24), 0)
    return h[:60] + struct.pack("<I", crc32c(h[:60]))


def walk_links(headers, head, link_span, command_spans):
    live = []
    seen = set()
    pc = head
    while pc:
        if len(seen) == 16 or pc in seen or pc & 63 or pc not in headers:
            raise ValueError("bad chain pointer or cycle")
        seen.add(pc)
        h = headers[pc]
        if len(h) != HEADER.size or not BASE + link_span.offset <= pc <= BASE + link_span.end - len(h):
            raise ValueError("header out of the DMA pool")
        magic, major, length, flags, count, cmds, next_link, seq, reserved, crc = HEADER.unpack(h)
        if (magic, major, length) != (b"P22L", 1, HEADER.size) or flags != int(next_link == 0):
            raise ValueError("header version or flags")
        if crc != crc32c(h[:60]) or reserved != bytes(24) or seq != len(live):
            raise ValueError("header integrity or sequence")
        if not 1 <= count <= LIMIT or cmds & 63 or not BASE <= cmds <= BASE + SIZE - GUARD - count * 8:
            raise ValueError("invalid command extent")
        if not any(x.offset <= cmds - BASE and cmds - BASE + count * 8 <= x.end for x in command_spans):
            raise ValueError("command overlay outside allocated spans")
        if any(cmds < prior + words * 8 and prior < cmds + count * 8 for prior, words in live):
            raise ValueError("overlapping command segments")
        live.append((cmds, count))
        pc = next_link
    if not live:
        raise ValueError("empty chain")
    for off in seen:
        if any(off < cmds + words * 8 and cmds < off + HEADER.size for cmds, words in live):
            raise ValueError("header overlaps command payload")
    return live


def route_weights(start, size, weights=(1, 1, 1)):
    """Weighted byte credits over contiguous 4 KiB physical stripes."""
    if start % 32 or size % 32 or size <= 0 or len(weights) != 3 or min(weights) <= 0:
        raise ValueError("unaligned weight stream or invalid port weights")
    if start < BASE or start + size > BASE + SIZE - GUARD:
        raise ValueError("weight stream outside the allowed DMA pool")
    cursor = start
    sent = [0, 0, 0]
    total_weight = sum(weights)
    while cursor < start + size:
        count = min(4096 - (cursor & 4095), start + size - cursor)
        before = cursor - start
        index = max(range(3), key=lambda i: ((before + count) * weights[i] - sent[i] * total_weight, -i))
        sent[index] += count
        yield PORTS[index], cursor, count
        cursor += count


def make_plan(board_ledger, out):
    with board_ledger.open(newline="") as f:
        board = {row["region"]: row for row in csv.DictReader(f)}
    model = int(board["model_image"]["bytes"])
    if (model != 516950656 or int(board["tail_guard"]["bytes"]) != GUARD or
            int(board["kv8_heap_max"]["bytes"]) != KV_BYTES):
        raise ValueError("unexpected Step 16D board ledger")
    spans = layout(model)
    named = {s.name: s for s in spans}
    first = BASE + named["link_headers"].offset
    second = first + HEADER.size
    commands = [named["cmdq0"], named["cmdq1"]]
    headers = {
        first: link_header(LIMIT, BASE + commands[0].offset, second, 0),
        second: link_header(WORDS - LIMIT, BASE + commands[1].offset, 0, 1),
    }
    if sum(count for _, count in walk_links(headers, first, named['link_headers'], commands)) != WORDS:
        raise ValueError("chain lost words")
    out.mkdir(parents=True, exist_ok=True)
    (out / "cmdq-link-headers.bin").write_bytes(headers[first] + headers[second])
    with (out / "pool-layout.csv").open("w", newline="") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(("region", "offset", "end_exclusive", "bytes", "physical_hex"))
        for span in spans:
            csv_writer.writerow((span.name, span.offset, span.end, span.size, hex(BASE + span.offset)))
    samples = {}
    for sizes in ((1, 1, 1), (4, 4, 3)):
        tally = dict.fromkeys(PORTS, 0)
        for port, _, n in route_weights(BASE, model, sizes):
            tally[port] += n
        samples[str(sizes)] = tally
    result = {
        "pool_bytes": SIZE, "tail_guard_bytes": GUARD, "free_bytes": named["unallocated"].size,
        "kv_bytes": KV_BYTES, "cmdq_words": WORDS, "link_head": hex(first),
        "commands_per_link": [LIMIT, WORDS - LIMIT], "link_count": len(headers),
        "aligned_weight_example_bytes": samples, "spans": [asdict(span) for span in spans],
    }
    (out / "pool-planning.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "spans"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step16d_csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    make_plan(args.step16d_csv, args.output)
