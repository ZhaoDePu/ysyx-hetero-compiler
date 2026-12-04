"""Wave2's chronological max/denominator/mix recurrence using existing VC ops."""
from tools.vc_asm import assemble


def microcode():
    update = """
@attn_update
LOAD s0 6
LOAD s1 7
CONST s2 0
LOOP 1
LOOP 16
LOAD v0 0
LOAD v1 1
EXEC s3 v0 v1 s7 9 0 0
EXEC s2 s2 s3 s7 0 0 0
AGAIN
AGAIN
CONST s3 0x3d80
EXEC s2 s2 s3 s7 1 0 0
EXEC s3 s0 s2 s7 5 0 0
EXEC s4 s0 s3 s7 11 0 0
EXEC s5 s2 s3 s7 11 0 0
EXEC s4 s4 s4 s4 6 0 0
EXEC s5 s5 s5 s5 6 0 0
EXEC s1 s1 s4 s7 1 0 0
EXEC s1 s1 s5 s7 0 0 0
STORE s3 6
STORE s1 7
LOOP 16
LOAD v0 3
LOAD v1 2
EXEC v0 v0 s4 s7 1 0 0
EXEC v1 v1 s5 s7 1 0 0
EXEC v0 v0 v1 s7 0 0 0
STORE v0 3
AGAIN
END
"""
    # The first LOOP in Wave2 increments the outer address, so the job
    # uses outer_shift=0 to address consecutive lines in both loops.
    finish = """
@attn_finish
LOAD s1 7
EXEC s1 s1 s1 s1 6 2 0
LOOP work
LOAD v0 3
EXEC v0 v0 s1 s1 1 0 0
STORE v0 5
LOAD v1 4
EXEC v1 v1 v1 v1 6 3 0
EXEC v0 v0 v1 s1 1 0 0
STORE v0 3
AGAIN
END
"""
    return {key:assemble(text)[0] for key,text in
            (("update",update),("finish",finish))}
