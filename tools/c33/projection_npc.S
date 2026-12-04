
/* One START, bounded immutable prelude, then grouped projection tiles.
 * Header: tile count, absolute address of the six records reused below.
 * Each prelude record is a static PUSH or explicit queue fence. */
.option norvc
.option norelax
.text
.global _start
_start:
    lui x1,0x10000
    addi x15,x0,1024
    addi x3,x15,0
    addi x11,x0,0
    addi x5,x0,0
.ifdef MULTI
    lw x3,0(x15)
chain_next:
    lw x14,4(x15)
    beq x3,x14,chain_done
    lw x14,52(x3)
    beq x14,x0,chain_push
    addi x9,x0,2
    beq x14,x9,chain_fence
    addi x9,x0,5
    bne x14,x9,fault
    lw x13,0(x3)
    beq x13,x0,fault
    addi x12,x3,64
    addi x11,x0,0
    jal x0,next_tile
chain_push:
    jal x8,plain
    jal x0,chain_advance
chain_fence:
    lw x9,36(x3)
    sw x9,124(x1)
    lw x9,132(x1)
chain_advance:
    addi x3,x3,64
    jal x0,chain_next
chain_done:
    addi x9,x0,127
    sw x9,124(x1)
    lw x9,132(x1)
    ebreak
.else
    lw x13,0(x15)
    beq x13,x0,fault
    lw x12,4(x15)
    addi x3,x15,64
prefix:
    beq x3,x12,next_tile
    lw x14,52(x3)
    beq x14,x0,prefix_push
    lw x9,36(x3)
    sw x9,124(x1)
    lw x9,132(x1)
    jal x0,prefix_advance
prefix_push:
    jal x8,plain
prefix_advance:
    addi x3,x3,64
    jal x0,prefix
.endif
next_tile:
    addi x3,x12,0
    jal x8,ld_patch
    addi x3,x12,64
    jal x8,ld_patch
    addi x9,x0,3
    sw x9,124(x1)
    lw x9,132(x1)
    addi x3,x12,128
    jal x8,tc_patch
    jal x8,ack
    addi x11,x11,1
    bne x11,x13,next_tile
.ifdef MULTI
    addi x3,x12,192
    jal x0,chain_next
.else
    addi x3,x12,192
    jal x8,plain
    addi x3,x12,256
    jal x8,plain
    addi x9,x0,16
    sw x9,124(x1)
    lw x9,132(x1)
    addi x3,x12,320
    jal x8,plain
    addi x9,x0,127
    sw x9,124(x1)
    lw x9,132(x1)
    ebreak
.endif
fault:
    ecall
plain:
    addi x4,x0,0
    addi x6,x0,0
    jal x0,push
ld_patch:
    addi x4,x11,0
    addi x6,x0,0
    jal x0,push
tc_patch:
    addi x4,x0,0
    addi x6,x11,0
push:
    lw x9,0(x3)
    sw x9,64(x1)
    lw x9,4(x3)
    sw x9,68(x1)
    lw x9,8(x3)
    add x9,x9,x4
    sw x9,72(x1)
    lw x9,12(x3)
    add x9,x9,x6
    sw x9,76(x1)
    lw x9,16(x3)
    sw x9,80(x1)
    lw x9,20(x3)
    sw x9,84(x1)
    lw x9,24(x3)
    sw x9,88(x1)
    lw x9,28(x3)
    sw x9,92(x1)
    lw x9,32(x3)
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
