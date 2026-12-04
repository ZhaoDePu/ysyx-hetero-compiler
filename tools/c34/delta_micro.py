"""Live lane extraction, compact score gathering, and staged DN recurrence."""
from tools.c34.layers import asm


def select_gain():
    return asm("gain_lanes", (
        "LOAD v0 0", "LOAD v1 1", "EXEC s0 v0 s0 s0 8 0 0", "EXEC s1 v1 s0 s0 8 0 0",
        "STORE s0 2", "STORE s1 3"))


def l2_or_gated(gated):
    # Two nested loops preserve Wave2's per-head sum of 16-lane DOTs.
    first = ["LOAD s6 2", "LOAD s7 3", "LOOP work", "CONST s0 0", "LOOP 8",
             "LOAD v0 0", "EXEC s1 v0 v0 s0 9 0 0", "EXEC s0 s0 s1 s0 0 0 0", "AGAIN"]
    if gated:
        first += ["CONST s1 0x3c00", "EXEC s0 s0 s1 s0 1 0 0"]
    first += ["EXEC s0 s0 s6 s0 0 0 0", "EXEC s0 s0 s0 s0 6 1 0", "LOOP 8",
              "LOAD v0 0", "EXEC v0 v0 s0 s0 1 0 0"]
    if gated:
        first += ["LOAD v1 4", "EXEC v0 v0 v1 s0 1 0 0",
                  "LOAD v1 5", "EXEC v1 v1 v1 v1 6 5 0", "EXEC v0 v0 v1 s0 1 0 0"]
    else:
        first += ["EXEC v0 v0 s7 s0 1 0 0"]
    return asm("gated_norm" if gated else "l2",first+["STORE v0 1", "AGAIN", "AGAIN"])


def recurrence():
    return asm("dn_rows", (
        "LOOP work", "LOAD s0 0", "LOAD s1 1", "LOAD s7 8", "LOAD v0 2",
        "MASK s7 0", "EXEC s2 v0 s0 s0 8 0 0", "MASK s7 1",
        "CONST s3 0", "LOOP 8", "LOAD v0 7", "LOAD v1 3", "EXEC s4 v0 v1 s0 9 0 0",
        "EXEC s3 s3 s4 s0 0 0 0", "AGAIN",
        "EXEC s3 s0 s3 s0 1 0 0", "EXEC s3 s2 s3 s0 11 0 0", "EXEC s3 s1 s3 s0 1 0 0",
        "CONST s5 0", "LOOP 8", "LOAD v0 7", "LOAD v1 3", "LOAD v2 4",
        "EXEC v0 v0 s0 s0 1 0 0", "EXEC v1 v1 s3 s0 1 0 0", "EXEC v0 v0 v1 s0 0 0 0",
        "STORE v0 6", "EXEC s4 v0 v2 s0 9 0 0", "EXEC s5 s5 s4 s0 0 0 0",
        "AGAIN", "STORE s5 5", "AGAIN"))


def gather():
    return asm("gather_score", (
        "LOOP work", "EXEC v1 s0 s0 s0 3 0 0", "LOOP 16",
        "LOAD s1 0", "LOAD v0 1", "EXEC v0 s1 v0 s0 14 0 0",
        "EXEC v1 v1 v0 s0 3 0 0", "AGAIN",
        "STORE v1 2", "AGAIN"))
