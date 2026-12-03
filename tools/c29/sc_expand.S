/* Expand independent, already-transposed B0/B1 half-lines in the
 * bank-3 SC aperture: a 64 B header, then input, then output at 0x10000.
 * 32 lanes process distinct lines. The high 32 B of each output are zero. */
.option norvc
.option norelax
.text
.globl _start
_start:
    lui   x13,0x40
    sub   x13,x13,x2
    srli  x13,x13,7
    slli  x1,x13,5
    addi  x1,x1,64
    slli  x13,x13,6
    lui   x12,0x10
    add   x13,x13,x12
    lw    x14,0(x0)
    beq   x14,x0,done
loop:
    lw    x3,0(x1)
    lw    x4,4(x1)
    lw    x5,8(x1)
    lw    x6,12(x1)
    lw    x7,16(x1)
    lw    x8,20(x1)
    lw    x9,24(x1)
    lw    x10,28(x1)
    sw    x3,0(x13)
    sw    x4,4(x13)
    sw    x5,8(x13)
    sw    x6,12(x13)
    sw    x7,16(x13)
    sw    x8,20(x13)
    sw    x9,24(x13)
    sw    x10,28(x13)
    sw    x0,32(x13)
    sw    x0,36(x13)
    sw    x0,40(x13)
    sw    x0,44(x13)
    sw    x0,48(x13)
    sw    x0,52(x13)
    sw    x0,56(x13)
    sw    x0,60(x13)
    addi  x1,x1,1024
    addi  x13,x13,2047
    addi  x13,x13,1
    addi  x14,x14,-1
    bne   x14,x0,loop
done:
    ebreak
