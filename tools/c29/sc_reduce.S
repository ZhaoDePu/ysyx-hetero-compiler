/* Q_SC: 32 lanes, one output column per lane.
 * Local arena: 0 = group count, 0x40 = G*192 packed s48 partials,
 * 0x4000 = 32 little-endian FP32 results. Only clean terms are admissible. */
.option norvc
.option norelax
.text
.globl _start
_start:
    lui   x13,0x40
    sub   x13,x13,x2
    srli  x13,x13,7
    slli  x1,x13,1
    slli  x13,x13,2
    add   x1,x1,x13
    andi  x6,x1,2
    andi  x1,x1,-4
    addi  x1,x1,64
    lui   x7,0x4
    add   x13,x13,x7
    lw    x5,0(x0)
    addi  x3,x0,0
    addi  x4,x0,0
    beq   x5,x0,convert
reduce:
    lw    x7,0(x1)
    lw    x8,4(x1)
    beq   x6,x0,even
    srli  x9,x7,16
    slli  x10,x8,16
    or    x9,x9,x10
    srai  x10,x8,16
    jal   x0,accumulate
even:
    addi  x9,x7,0
    slli  x10,x8,16
    srai  x10,x10,16
accumulate:
    add   x3,x3,x9
    sltu  x11,x3,x9
    add   x4,x4,x10
    add   x4,x4,x11
    slli  x11,x4,16
    srai  x11,x11,16
    beq   x11,x4,next
    blt   x4,x0,sat_neg
    addi  x3,x0,-1
    lui   x4,0x8
    addi  x4,x4,-1
    jal   x0,next
sat_neg:
    addi  x3,x0,0
    lui   x4,0xffff8
next:
    addi  x1,x1,192
    addi  x5,x5,-1
    bne   x5,x0,reduce

convert:
    srai  x11,x3,31
    beq   x11,x4,qsign
    lui   x3,0x80000
    blt   x4,x0,qsign
    addi  x3,x3,-1
qsign:
    srai  x11,x3,31
    xor   x7,x3,x11
    sub   x7,x7,x11
    beq   x7,x0,store
    addi  x9,x0,142
normalize:
    blt   x7,x0,rounded
    slli  x7,x7,1
    addi  x9,x9,-1
    jal   x0,normalize
rounded:
    andi  x10,x7,255
    slli  x7,x7,1
    srli  x7,x7,9
    addi  x14,x0,128
    bltu  x14,x10,round_up
    bne   x14,x10,combine
    andi  x14,x7,1
    beq   x14,x0,combine
round_up:
    addi  x7,x7,1
combine:
    slli  x9,x9,23
    add   x7,x7,x9
    slli  x11,x11,31
    or    x7,x7,x11
store:
    sw    x7,0(x13)
    ebreak
