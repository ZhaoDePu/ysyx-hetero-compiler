"""Emit checked RV32E VQ PUSH loops for repeated affine descriptor batches."""
from collections import Counter
from dataclasses import dataclass
import struct

RECORD = struct.Struct("<16I")
MASK = 0xFFFFFFFF
OFFSETS = (*range(64, 100, 4), 108, 112, 116, 120)

PREAMBLE = """.option norvc
.option norelax
.text
.global _start
_start:
    lui x1, 0x10000
    lw x2, 0(x1)
    lui x3, 0x56313
    addi x3, x3, 0x241
    bne x2, x3, fault
    lw x2, 4(x1)
    lui x3, 0x10
    addi x3, x3, 3
    bne x2, x3, fault
    lw x2, 16(x1)
    andi x2, x2, 15
    addi x3, x0, 15
    bne x2, x3, fault
"""


@dataclass(frozen=True)
class HotProgram:
    asm: str
    loop_pushes: int
    repetitions: int
    loop_instructions: int
    stage_writes_on_entry: int
    changed_words_per_push: tuple


def s32(value):
    return ((value + (1 << 31)) & MASK) - (1 << 31)


def li(reg, value):
    value = s32(value)
    if -2048 <= value <= 2047:
        return [f"addi {reg}, x0, {value}"]
    top = (value + 2048) >> 12
    low = value - (top << 12)
    code = [f"lui {reg}, 0x{top & 0xFFFFF:x}"]
    if low:
        code.append(f"addi {reg}, {reg}, {low}")
    return code


def unpack_pushes(records):
    """Validate framing and the VQ dependency domain, without reordering jobs."""
    pushes = []
    issued = [0] * 7
    for raw in records:
        if len(raw) != RECORD.size:
            raise ValueError("VQ records must be 64 bytes")
        words = RECORD.unpack(raw)
        ctl = words[8]
        queue = ctl & 7
        if any(words[13:]) or ctl >> 22 or queue == 7:
            raise ValueError("expected a well-formed VQ PUSH (no WAIT/FENCE in a hot block)")
        for slot in range(3):
            if ctl & (1 << (3 + slot)):
                dep_q = (ctl >> (13 + slot * 3)) & 7
                distance = words[9 + slot]
                relative = bool(ctl & (1 << (6 + slot)))
                if dep_q == 7 or distance > issued[dep_q] or (relative and distance == 0):
                    raise ValueError("VQ dependency is outside the issued tickets")
        issued[queue] += 1
        pushes.append(words[:13])
    return pushes


def compile_hot(records, width, *, before=(), after=()):
    """Compile a whole job, beginning at START, to a zero-TCM-data hot loop.

    Each word at each site must be affine modulo 2^32 across repetitions.
    Compile-time matching includes all descriptor, queue/wait and mailbox
    words. Q0-Q6 share one staging window. No stage contents from a previous
    job are relied on. Unsafe/non-affine inputs require a different schedule
    or the generic interpreter.
    """
    before, records, after = tuple(before), tuple(records), tuple(after)
    all_pushes = unpack_pushes((*before, *records, *after))
    seq = all_pushes[len(before):len(before)+len(records)]
    if not 1 <= width <= len(seq) or len(seq) % width:
        raise ValueError("incomplete hot loop")
    reps = len(seq) // width
    slots = []
    for i in range(width):
        keys = []
        for word, start in enumerate(seq[i]):
            delta = s32(seq[i + width][word] - start) if reps > 1 else 0
            if any(((start + j * delta) & MASK) != seq[i + j * width][word]
                   for j in range(reps)):
                raise ValueError(f"not affine at PUSH {i}, word {word}")
            keys.append((start, delta))
        slots.append(tuple(keys))
    for keys in slots:
        if any(delta for _, delta in keys[8:]):
            raise ValueError("hot VQ control and wait words must be iteration-invariant")

    # Compare the entire global staging image at every position, including
    # the wrap from the last PUSH of one repetition to the next first PUSH.
    previous = tuple(((start - delta) & MASK, delta) for start, delta in slots[-1])
    changes = []
    for keys in slots:
        changes.append([i for i, (a, b) in enumerate(zip(previous, keys)) if a != b])
        previous = keys

    cache = {}
    available = [f"x{i}" for i in range(4, 16)]
    changing = sorted({key for keys in slots for key in keys if key[1]})
    if len(changing) > len(available):
        raise ValueError("hot loop requires too many affine operands for RV32E")
    for key in changing:
        cache[key] = available.pop(0)

    const_score = Counter()
    for keys, indices in zip(slots, changes):
        for i in indices:
            start, inc = keys[i]
            if start and not inc:
                const_score[start] += len(li("x2", start))
    for _, delta in changing:
        if not -2048 <= delta <= 2047:
            const_score[delta & MASK] += len(li("x2", delta))
    for value, _ in sorted(const_score.items(), key=lambda x: (-x[1], x[0])):
        if not available:
            break
        cache[value, 0] = available.pop(0)

    setup = []
    for (start, _), reg in cache.items():
        setup.extend(li(reg, start))
    setup.extend(li("x3", reps))

    def store(key, offset):
        if key in cache:
            return [f"sw {cache[key]}, {offset}(x1)"]
        value, inc = key
        if inc:
            raise AssertionError("unallocated dynamic value")
        if value == 0:
            return [f"sw x0, {offset}(x1)"]
        return [*li("x2", value), f"sw x2, {offset}(x1)"]

    for key, offset in zip(slots[0], OFFSETS):
        setup.extend(store(key, offset))
    body = []
    for keys, indices in zip(slots, changes):
        for i in indices:
            body.extend(store(keys[i], OFFSETS[i]))
        body.append("sw x0, 100(x1)")

    for key in changing:
        _, delta = key
        reg = cache[key]
        if -2048 <= delta <= 2047:
            body.append(f"addi {reg}, {reg}, {delta}")
        else:
            increment = cache.get((delta & MASK, 0))
            if increment is None:
                body.extend(li("x2", delta))
                increment = "x2"
            body.append(f"add {reg}, {reg}, {increment}")
    body.extend(("addi x3, x3, -1", "bne x3, x0, again"))
    epilogue = ("addi x2, x0, 127", "sw x2, 124(x1)", "lw x2, 132(x1)", "ebreak")

    def block(lines):
        return "".join("    " + line + "\n" for line in lines)

    def static_edge(rows):
        lines = []
        for row in rows:
            for value, offset in zip(row, OFFSETS):
                # Use x2 only; this must not depend on setup registers.
                lines.extend([*li("x2", value), f"sw x2, {offset}(x1)"] if value
                             else [f"sw x0, {offset}(x1)"])
            lines.append("sw x0, 100(x1)")
        return block(lines)

    asm = (PREAMBLE + static_edge(all_pushes[:len(before)]) + block(setup) + "again:\n" + block(body)
           + static_edge(all_pushes[len(before)+len(records):]) + block(epilogue) + "fault:\n    ecall\n")
    return HotProgram(asm, width, reps, len(body), len(OFFSETS),
                      tuple(map(len, changes)))
