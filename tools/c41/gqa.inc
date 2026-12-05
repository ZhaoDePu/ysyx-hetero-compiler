/* Source selector and descriptor geometry were proved by c41.gqa.rewrite.
 * The active layer's context views own K/V. Every consume follows both loads,
 * and the next pair may overwrite K/V only after the previous VC completes. */
gqa_run:
    byte x10,x6
    addi x6,x0,2
    bgeu x10,x6,fault
    lw x13,68(x2)
    beq x13,x0,next
    addi x10,x10,24
    slli x10,x10,26
    jal x9,relocate
    addi x7,x10,0
    lui x8,0x40
    add x8,x8,x7
gqa_next:
    sw x0,96(x1)
    sw x7,64(x1)
    lw x10,36(x2)
    sw x10,68(x1)
    lui x10,0x4000
    sw x10,72(x1)
    addi x6,x0,984
    sw x6,76(x1)
    sw x0,80(x1)
    sw x0,84(x1)
    sw x0,88(x1)
    sw x0,92(x1)
    sw x0,100(x1)
    addi x10,x0,1
    sw x10,96(x1)
    sw x8,64(x1)
    lui x10,0x8000
    sw x10,72(x1)
    sw x0,100(x1)
    fence 3
    addi x10,x0,4
    sw x10,96(x1)
    lui x10,0xfffc2
    addi x10,x10,217
    sw x10,64(x1)
    lui x10,0x4600
    addi x10,x10,3
    sw x10,68(x1)
    addi x10,x0,8
    sw x10,72(x1)
    sw x0,76(x1)
    sw x0,100(x1)
    fence 16
    addi x7,x7,1024
    addi x8,x8,1024
    addi x13,x13,-1
    bne x13,x0,gqa_next
    jal x0,next
