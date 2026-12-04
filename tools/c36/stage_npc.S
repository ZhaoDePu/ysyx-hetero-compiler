/* C35 native strided repeats and mailbox drain. */
.option norvc
.option norelax
.text
.global _start
_start:
    lui x1,0x10000
    addi x15,x0,1024
    addi x5,x0,0
    lw x3,0(x15)
chain_next:
    lw x14,4(x15)
    beq x3,x14,chain_done
    lw x14,0(x3)
    andi x14,x14,1792
    beq x14,x0,chain_push
    addi x9,x0,512
    beq x14,x9,chain_fence
    addi x9,x0,1024
    beq x14,x9,sparse_push
    addi x9,x0,1536
    beq x14,x9,strided_repeat
    addi x9,x0,1792
    beq x14,x9,strided_repeat
    addi x9,x0,1280
    bne x14,x9,fault
    lw x13,0(x3)
    andi x13,x13,255
    beq x13,x0,fault
    addi x12,x3,4
    addi x11,x0,0
    jal x0,next_tile
strided_repeat:
    lw x13,0(x3)
    andi x13,x13,255
    beq x13,x0,fault
    addi x12,x3,8
    addi x11,x0,0
    addi x2,x0,0
    lw x9,-8(x12)
    andi x9,x9,256
    beq x9,x0,strided_tile
    /* Read the tied matrix offset from the literal C31L directory.
       The host validates the full table before emitting this image. */
    lw x9,8(x15)
    beq x9,x0,strided_tile
    lw x4,0(x9)
    lui x6,0x4c313
    addi x6,x6,835
    bne x4,x6,fault
    lw x4,48(x9)
    slli x4,x4,4
    lw x6,12(x9)
    add x6,x6,x4
    add x6,x6,x9
    lw x2,0(x6)
strided_tile:
    addi x3,x12,0
    jal x8,segment_patch
    addi x3,x12,36
    jal x8,segment_patch
    addi x9,x0,3
    sw x9,124(x1)
    lw x9,132(x1)
    addi x3,x12,72
    lw x9,-8(x12)
    andi x9,x9,256
    beq x9,x0,strided_vc
    jal x8,tc_patch
    jal x8,ack
    jal x0,strided_next
strided_vc:
    jal x8,plain
    addi x9,x0,16
    sw x9,124(x1)
    lw x9,132(x1)
strided_next:
    lw x9,-4(x12)
    add x2,x2,x9
    addi x11,x11,1
    bne x11,x13,strided_tile
    addi x3,x12,108
    jal x0,chain_next
sparse_push:
    lw x4,0(x3)
    andi x13,x4,7
    slli x4,x4,13
    lui x7,0x80000
    addi x3,x3,4
    addi x6,x1,64
    addi x14,x1,96
sparse_word:
    addi x9,x0,0
    bltu x4,x7,sparse_zero
    lw x9,0(x3)
    addi x3,x3,4
sparse_zero:
    sw x9,0(x6)
    addi x6,x6,4
    slli x4,x4,1
    bne x6,x14,sparse_word
    sw x13,96(x1)
    sw x0,108(x1)
    sw x0,112(x1)
    sw x0,116(x1)
    sw x0,120(x1)
    sw x0,100(x1)
    jal x0,chain_next
chain_push:
    jal x8,plain
    addi x3,x3,36
    jal x0,chain_next
chain_fence:
    lw x9,0(x3)
    andi x9,x9,127
    sw x9,124(x1)
    lw x9,132(x1)
    addi x3,x3,4
    jal x0,chain_next
chain_done:
    addi x9,x0,127
    sw x9,124(x1)
    lw x9,132(x1)
    ebreak
next_tile:
    addi x3,x12,0
    jal x8,ld_patch
    addi x3,x12,36
    jal x8,ld_patch
    addi x9,x0,3
    sw x9,124(x1)
    lw x9,132(x1)
    addi x3,x12,72
    jal x8,tc_patch
    jal x8,ack
    addi x11,x11,1
    bne x11,x13,next_tile
    addi x3,x12,108
    jal x0,chain_next
fault:
    ecall
plain:
    addi x7,x0,0
    addi x4,x0,0
    addi x6,x0,0
    jal x0,push
ld_patch:
    addi x7,x0,0
    addi x4,x11,0
    addi x6,x0,0
    jal x0,push
tc_patch:
    addi x7,x0,0
    addi x4,x0,0
    addi x6,x11,0
    jal x0,push
segment_patch:
    addi x7,x2,0
    addi x4,x0,0
    addi x6,x0,0
push:
    lw x9,4(x3)
    add x9,x9,x7
    sw x9,64(x1)
    lw x9,8(x3)
    sw x9,68(x1)
    lw x9,12(x3)
    add x9,x9,x4
    sw x9,72(x1)
    lw x9,16(x3)
    add x9,x9,x6
    sw x9,76(x1)
    lw x9,20(x3)
    sw x9,80(x1)
    lw x9,24(x3)
    sw x9,84(x1)
    lw x9,28(x3)
    sw x9,88(x1)
    lw x9,32(x3)
    sw x9,92(x1)
    lw x9,0(x3)
    sw x9,96(x1)
    sw x0,108(x1)
    sw x0,112(x1)
    sw x0,116(x1)
    sw x0,120(x1)
    sw x0,100(x1)
    jalr x0,0(x8)
ack:
    lw x9,136(x1)
    andi x9,x9,1
    beq x9,x0,ack
    lw x4,144(x1)
    lw x6,148(x1)
    lw x9,140(x1)
    lw x7,144(x1)
    bne x4,x7,ack
    lw x7,148(x1)
    bne x6,x7,ack
    addi x5,x5,1
    bne x5,x6,fault
    sw x4,152(x1)
    sw x6,156(x1)
    addi x9,x0,3
    sw x9,96(x1)
    sw x5,124(x1)
    lw x9,128(x1)
    jalr x0,0(x8)
