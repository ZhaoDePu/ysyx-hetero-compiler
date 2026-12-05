.section .text.entry,"ax"
.global _start
_start:
    lui sp, 4
    jal ra, g3_npc
    ebreak
