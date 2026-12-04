
/* G15D starts each thread with a private 128 B stack. */
.option norvc
.option norelax
.text
.global _start
_start:
    lui  a0,0x40
    sub  a0,a0,sp
    srli a0,a0,7
    jal  ra,c32_sc_run
    ebreak
/* Compiler lowering of the constant three-line scale stride. */
.global __mulsi3
__mulsi3:
    addi a2,zero,0
    beq  a1,zero,3f
1:  andi a3,a1,1
    beq  a3,zero,2f
    add  a2,a2,a0
2:  slli a0,a0,1
    srli a1,a1,1
    bne  a1,zero,1b
3:  addi a0,a2,0
    jalr zero,0(ra)
