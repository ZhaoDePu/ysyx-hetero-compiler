/* Two-tile prefetch. x13 = tile_index * 256 + remaining. x14 is
 * the DDR address of the most recently submitted pair. x11 points to a
 * 256-byte, shape-specialized descriptor template in read-only TCM. */
hot_run:
    byte x13,x6
    beq x13,x0,fault
    byte x10,x6
    slli x10,x10,8
    lw x11,80(x2)
    add x14,x11,x10
    addi x11,x0,0
    jal x9,value
    jal x9,relocate
    addi x11,x14,0
    addi x14,x10,0
    addi x8,x0,0
    addi x6,x0,1
    bne x13,x6,hot_first_pair
    addi x8,x0,2
hot_first_pair:
    jal x9,hot_load
hot_pair:
    srli x6,x13,8
    addi x10,x0,112
    bne x6,x10,hot_pair_load
    /* The first 112 output stripes retired before their mailbox ACKs.
     * The VC scans only those stripes while TC writes stripes >=112. */
    addi x10,x0,4
    sw x10,96(x1)
    lw x10,208(x11)
    sw x10,64(x1)
    lw x10,212(x11)
    sw x10,68(x1)
    lw x10,216(x11)
    sw x10,72(x1)
    lw x10,220(x11)
    sw x10,76(x1)
    sw x0,80(x1)
    sw x0,84(x1)
    sw x0,88(x1)
    sw x0,92(x1)
    sw x0,100(x1)
hot_pair_load:
#ifdef C40_TICKET_PREFETCH
    jal x0,hot_compute
hot_load_next_bank:
#endif
    andi x6,x13,255
    addi x10,x0,3
    bltu x6,x10,hot_compute
    lw x7,0(x11)
    slli x7,x7,1
    add x14,x14,x7
    srli x8,x13,9
    andi x8,x8,1
    xori x8,x8,1
    bne x6,x10,hot_prefetch
    ori x8,x8,2
hot_prefetch:
    jal x9,hot_load
#ifdef C40_TICKET_PREFETCH
    jal x0,hot_ack_pair
#endif
hot_compute:
#ifdef C40_TICKET_PREFETCH
    /* Snapshot current bank's LD tickets before posting the younger pair. */
    addi x6,x0,1
#else
    /* Relative distance 1 is the newest ticket. Use distance 2 when
     * a younger pair has already been prefetched into the other bank. */
    andi x10,x13,255
    sltiu x10,x10,3
    addi x6,x0,2
    sub x6,x6,x10
#endif
    sw x6,108(x1)
    sw x6,112(x1)
    srli x8,x13,8
    andi x8,x8,2
    jal x9,hot_tc
    andi x6,x13,255
    addi x10,x0,1
#ifdef C39_TURBO
    beq x6,x10,hot_ack_tail
#else
    beq x6,x10,hot_done
#endif
    srli x8,x13,8
    andi x8,x8,2
    addi x8,x8,1
    jal x9,hot_tc
#ifdef C40_TICKET_PREFETCH
    /* Both TC jobs own the current bank. The other bank was retired
     * before this pair and can accept the next loads during TC compute. */
    andi x6,x13,255
    addi x10,x0,3
    bgeu x6,x10,hot_load_next_bank
hot_ack_pair:
#endif
#ifdef C39_TURBO
    jal x4,hot_ack
    jal x4,hot_ack
#endif
    andi x6,x13,255
    addi x10,x0,2
    beq x6,x10,hot_done
    addi x13,x13,510
    jal x0,hot_pair
#ifdef C39_TURBO
    jal x0,hot_done
hot_ack_tail:
    jal x4,hot_ack
#endif
hot_done:
    fence 8
    addi x13,x0,0
    addi x11,x0,0
    jal x0,next

/* Scale rectangles only write cfg+0/+1. Two banks have disjoint weights,
 * scale rows and static config. Changing the plane flag admits an odd tail. */
.macro hot_ld queue, base, bankshift
    addi x10,x0,\queue
    sw x10,96(x1)
    addi x10,x14,1024*\queue
    sw x10,64(x1)
#ifdef C39_TURBO
    .if \queue == 0
#endif
    lw x10,36(x2)
    sw x10,68(x1)
    sw x0,72(x1)
#ifdef C39_TURBO
    .endif
#endif
    lw x10,\base+12(x11)
    andi x6,x8,2
    .if \queue == 0
    beq x6,x0,9f
    lw x10,8(x11)
9:
    .else
    slli x6,x6,29
    xor x10,x10,x6
    .endif
    andi x6,x8,1
    slli x6,x6,\bankshift
    or x10,x10,x6
    sw x10,76(x1)
#ifdef C39_TURBO
    .if \queue == 0
    sw x0,80(x1)
    sw x0,84(x1)
    sw x0,88(x1)
    sw x0,92(x1)
    .else
    lui x10,0x120
#else
    lw x10,\base+16(x11)
#endif
    sw x10,80(x1)
    lw x10,\base+20(x11)
    sw x10,84(x1)
    lw x10,\base+24(x11)
    sw x10,88(x1)
#ifdef C39_TURBO
    .endif
#else
    lw x10,\base+28(x11)
    sw x10,92(x1)
#endif
    sw x0,100(x1)
.endm

hot_load:
    hot_ld 0,16,2
    hot_ld 1,48,0
    jalr x0,0(x9)

hot_tc:
    slli x7,x8,5
    add x7,x7,x11
    addi x7,x7,80
    andi x8,x8,1
    srli x12,x13,8
    add x12,x12,x8
#ifdef C39_TURBO
    bne x8,x0,hot_tc_low
#endif
    lui x10,0x10
    addi x10,x10,219
    sw x10,96(x1)
#ifdef C39_TURBO
hot_tc_low:
#endif
    lw x10,0(x7)
    sw x10,64(x1)
    lw x10,4(x7)
    sw x10,68(x1)
    lw x10,8(x7)
    sw x10,72(x1)
    lw x10,12(x7)
    add x10,x10,x12
    sw x10,76(x1)
#ifdef C39_TURBO
    bne x8,x0,hot_tc_push
#endif
    lw x10,16(x7)
    sw x10,80(x1)
    lw x10,20(x7)
    sw x10,84(x1)
    lw x10,24(x7)
    sw x10,88(x1)
    lw x10,28(x7)
    sw x10,92(x1)
#ifdef C39_TURBO
hot_tc_push:
#endif
    sw x0,100(x1)
#ifndef C39_TURBO
    jal x4,ack
#endif
    jalr x0,0(x9)
#ifdef C39_TURBO

/* The mailbox holds the result, epoch and sequence until valid ACK.
 * Read the data only for jobs whose result is consumed by NPC. */
hot_ack:
    lw x10,136(x1)
    beq x10,x0,hot_ack
    lw x6,144(x1)
    lw x12,148(x1)
    addi x5,x5,1
    bne x5,x12,fault
    sw x6,152(x1)
    sw x12,156(x1)
    jalr x0,0(x4)

#endif
