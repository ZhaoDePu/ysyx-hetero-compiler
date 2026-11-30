"""Plan the verified Phase 22A opcode-8 arena within the Step 16D 512 MiB pool."""
import argparse
import csv

try:
    from .pool_plan import Span, BASE, SIZE, GUARD, LIMIT, WORDS, KV_BYTES, align, validate_spans
except ImportError:
    from pool_plan import Span, BASE, SIZE, GUARD, LIMIT, WORDS, KV_BYTES, align, validate_spans


def layout(model_bytes, first=LIMIT, second=WORDS - LIMIT):
    if not 1 <= first <= LIMIT or not 1 <= second <= LIMIT:
        raise ValueError("invalid Phase 22A command count")
    spans = [Span("model", 0, model_bytes)]
    for name, size, alignment in (
        ("kv8", KV_BYTES, 4096),
        ("eq_perm", 2 << 20, 4096),
        ("work", 1 << 20, 4096),
        ("cmdq0", align(first * 8, 32), 32),
        ("cmdq1", align(second * 8, 32), 32),
    ):
        spans.append(Span(name, align(spans[-1].end, alignment), size))
    end = spans[-1].end
    spans += [Span("unallocated", end, SIZE - GUARD - end), Span("guard", SIZE - GUARD, GUARD)]
    validate_spans(spans)
    return spans


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step16d_csv", type=argparse.FileType("r"))
    parser.add_argument("output", type=argparse.FileType("w"))
    args = parser.parse_args()
    data = {row["region"]: int(row["bytes"]) for row in csv.DictReader(args.step16d_csv)}
    if data["tail_guard"] != GUARD or data["kv8_heap_max"] != KV_BYTES:
        raise ValueError("unexpected Step 16D sizing")
    writer = csv.writer(args.output)
    writer.writerow(["region", "offset", "end_exclusive", "bytes", "physical_hex"])
    for row in layout(data["model_image"]):
        writer.writerow([row.name, row.offset, row.end, row.size, hex(BASE + row.offset)])
