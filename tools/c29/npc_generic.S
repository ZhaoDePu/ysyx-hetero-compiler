/* C28 record ABI. Control is written for every generic PUSH. */
.option norvc
.option norelax
.text
.global _start
_start:
    lui x1, 0x10000
    lui x2, 0x4
    addi x2, x2, 1024
    lui x13, 0x56313
    addi x13, x13, 0x241
    lw x12, 0(x1)
    bne x12, x13, fault
    lui x13, 0x10
    addi x13, x13, 3
    lw x12, 4(x1)
    bne x12, x13, fault
    lw x12, 16(x1)
    andi x12, x12, 15
    addi x13, x0, 15
    bne x12, x13, fault
    addi x15,x0,1024
    lw x5, 8(x15)
    lw x6, 12(x15)
    bltu x6,x5,fault
    addi x14,x0,8
    bltu x14,x6,fault
    lw x3, 0(x15)
    lw x4, 4(x15)
    jal x8, records
    slli x5,x5,3
    add x5,x15,x5
    lw x3,16(x5)
    lw x4,20(x5)
    jal x8, records
    addi x9,x0,127
    sw x9,124(x1)
    lw x9,132(x1)
    ebreak
fault:
    ecall
records:
    beq x4,x0,return_records
next:
    lw x7, 52(x3)
    beq x7,x0,push
    addi x9,x0,1
    beq x7,x9,wait
    addi x9,x0,2
    bne x7,x9,fault
    lw x9,36(x3)
    sw x9,124(x1)
    lw x9,132(x1)
    jal x0,advance
wait:
    lw x9,32(x3)
    sw x9,96(x1)
    lw x9,36(x3)
    sw x9,124(x1)
    lw x9,128(x1)
    jal x0,advance
push:
    /* 13 consecutive record words at different MMIO addresses. A write
       response already accounts for VQ acceptance or error. */
    lw x9, 0(x3)
    sw x9, 64(x1)
    lw x9, 4(x3)
    sw x9, 68(x1)
    lw x9, 8(x3)
    sw x9, 72(x1)
    lw x9, 12(x3)
    sw x9, 76(x1)
    lw x9, 16(x3)
    sw x9, 80(x1)
    lw x9, 20(x3)
    sw x9, 84(x1)
    lw x9, 24(x3)
    sw x9, 88(x1)
    lw x9, 28(x3)
    sw x9, 92(x1)
    lw x9, 32(x3)
    sw x9, 96(x1)
    lw x9, 36(x3)
    sw x9, 108(x1)
    lw x9, 40(x3)
    sw x9, 112(x1)
    lw x9, 44(x3)
    sw x9, 116(x1)
    lw x9, 48(x3)
    sw x9, 120(x1)
    sw x0,100(x1)
advance:
    addi x3,x3,64
    addi x4,x4,-1
    bne x4,x0,next
return_records:
    jalr x0,0(x8)
