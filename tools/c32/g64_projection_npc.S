
/* One START. Produce a shared G64 panel once, then reuse it for every QKV
 * window. Only the two read-only scale/zero rows are replaced per window. */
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
    lw x13,704(x15)
    beq x13,x0,fault
    addi x14,x15,192
load_input:
    jal x8,plain
    addi x3,x3,64
    bne x3,x14,load_input
    addi x9,x0,1
    sw x9,124(x1)
    lw x9,132(x1)
    jal x8,plain
    addi x9,x0,16
    sw x9,124(x1)
    lw x9,132(x1)
    addi x3,x15,256
    jal x8,plain
    addi x9,x0,32
    sw x9,124(x1)
    lw x9,132(x1)
next_tile:
    addi x3,x15,320
    jal x8,ld_patch
    addi x3,x15,384
    jal x8,ld_patch
    addi x9,x0,3
    sw x9,124(x1)
    lw x9,132(x1)
    addi x3,x15,448
    jal x8,tc_patch
    jal x8,ack
    addi x11,x11,1
    bne x11,x13,next_tile
    addi x3,x15,512
    jal x8,plain
    addi x3,x15,576
    jal x8,plain
    addi x9,x0,16
    sw x9,124(x1)
    lw x9,132(x1)
    addi x3,x15,640
    jal x8,plain
    addi x9,x0,127
    sw x9,124(x1)
    lw x9,132(x1)
    ebreak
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
