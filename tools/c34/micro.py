"""One-job per-query-head causal recurrence and cache metadata assembly."""
from tools.vc_asm import assemble


def attention():
    return assemble("""@causal_pair
CONST s0 0
CONST s1 0
LOOP work
LOAD v0 0
LOAD v1 1
EXEC s2 v0 v1 s0 9 0 0
EXEC s0 s0 s2 s0 0 0 0
LOAD v1 2
EXEC s2 v0 v1 s0 9 0 0
EXEC s1 s1 s2 s0 0 0 0
AGAIN
CONST s2 0x3d80
EXEC s0 s0 s2 s0 1 0 0
EXEC s1 s1 s2 s0 1 0 0
EXEC s3 s0 s1 s0 5 0 0
EXEC s0 s0 s3 s0 11 0 0
EXEC s1 s1 s3 s0 11 0 0
EXEC s0 s0 s0 s0 6 0 0
EXEC s1 s1 s1 s0 6 0 0
CONST s2 0
EXEC s2 s2 s2 s2 6 0 0
EXEC s3 s2 s0 s0 1 0 0
EXEC s3 s3 s1 s0 0 0 0
EXEC s3 s3 s3 s3 6 2 0
CONST s4 0
LOOP work
LOAD v0 3
EXEC v0 v0 s2 s0 1 0 0
EXEC v0 v0 s4 s0 0 0 0
EXEC v0 v0 s0 s0 1 0 0
LOAD v1 4
EXEC v1 v1 s1 s0 1 0 0
EXEC v0 v0 v1 s0 0 0 0
EXEC v0 v0 s3 s0 1 0 0
STORE v0 7
LOAD v2 5
EXEC v2 v2 v2 v2 6 3 0
EXEC v0 v0 v2 s0 1 0 0
STORE v0 6
AGAIN
END
""")[0]


def metadata():
    s=["@scales", "CONST s0 0", "EXEC v1 s0 s0 s0 3 0 0"]
    for lane in range(4):
        s += [f"LOAD s1 {lane}",f"LOAD v0 {4+lane}",
              "EXEC v0 s1 v0 s0 14 0 0","EXEC v1 v1 v0 s0 3 0 0"]
    s += ["STORE v1 8","END"]
    return assemble("\n".join(s))[0]
