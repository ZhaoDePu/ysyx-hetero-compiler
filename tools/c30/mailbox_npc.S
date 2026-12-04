/* Gen2.1 64-byte record runner. The bounded C30 compiler owns the table;
   bit 0 of header word 2 selects explicit mailbox drain records. */
.option norvc
.option norelax
.text
.global _start
_start:
    lui x1, 0x10000
    lui x13, 0x56313
    addi x13, x13, 0x241
    lw x12, 0(x1)
    bne x12, x13, fault
    lui x13, 0x10
    addi x13, x13, 3
    lw x12, 4(x1)
    bne x12, x13, fault
    addi x15, x0, 1024
    lw x3, 0(x15)
    lw x4, 4(x15)
    lw x5, 8(x15)
    addi x6, x0, 0
    addi x7, x0, 0
    addi x10, x0, 0
next:
    beq x4, x0, done
    lw x9, 52(x3)
    beq x9, x0, push
    addi x11, x0, 1
    beq x9, x11, wait
    addi x11, x0, 2
    beq x9, x11, fence
    addi x11, x0, 3
    beq x9, x11, explicit_mail
    addi x11, x0, 4
    bne x9, x11, fault
    /* Probe-only dispatch: compare last s32 and jump to a bounded tail. */
    andi x9, x5, 4
    beq x9, x0, fault
    beq x7, x0, fault
    lw x9, 0(x3)
    bne x10, x9, fallback
    lw x11, 4(x3)
    lw x4, 12(x3)
    addi x3, x11, 0
    jal x0, next
fallback:
    lw x11, 8(x3)
    lw x4, 16(x3)
    addi x3, x11, 0
    jal x0, next
fence:
    lw x9, 36(x3)
    sw x9, 124(x1)
    lw x9, 132(x1)
    jal x0, advance
wait:
    lw x9, 32(x3)
    sw x9, 96(x1)
    lw x9, 36(x3)
    sw x9, 124(x1)
    lw x9, 128(x1)
    jal x0, advance
push:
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
    sw x0, 100(x1)
    andi x9, x5, 1
    bne x9, x0, advance
    lw x9, 32(x3)
    andi x9, x9, 7
    addi x11, x0, 3
    bne x9, x11, advance
    lw x9, 20(x3)
    andi x9, x9, 1
    beq x9, x0, advance
    addi x14, x0, 1
    jal x0, mailbox
explicit_mail:
    andi x9, x5, 1
    beq x9, x0, fault
    lw x14, 0(x3)
    beq x14, x0, fault
    lw x13, 4(x3)
explicit_delay:
    beq x13, x0, mailbox
    addi x13, x13, -1
    jal x0, explicit_delay
mailbox:
    lw x9, 136(x1)
    andi x9, x9, 1
    beq x9, x0, mailbox
    lw x11, 144(x1)
    lw x12, 148(x1)
    lw x10, 140(x1)
    lw x13, 144(x1)
    bne x11, x13, mailbox
    lw x13, 148(x1)
    bne x12, x13, mailbox
    beq x7, x0, capture_epoch
    bne x11, x6, fault
capture_epoch:
    addi x6, x11, 0
    addi x7, x7, 1
    bne x7, x12, fault
    /* Only the conformance fixture issues deliberately wrong writes. */
    andi x9, x5, 2
    beq x9, x0, acknowledge
    addi x13, x11, -1
    sw x13, 152(x1)
    sw x12, 156(x1)
    lw x9, 136(x1)
    andi x9, x9, 1
    beq x9, x0, fault
    sw x11, 152(x1)
    addi x13, x12, 1
    sw x13, 156(x1)
    lw x9, 136(x1)
    andi x9, x9, 1
    beq x9, x0, fault
    sw x12, 156(x1)
    lw x9, 136(x1)
    andi x9, x9, 1
    beq x9, x0, fault
acknowledge:
    sw x11, 152(x1)
    sw x12, 156(x1)
    addi x14, x14, -1
    bne x14, x0, mailbox
advance:
    addi x3, x3, 64
    addi x4, x4, -1
    jal x0, next
done:
    addi x9, x0, 127
    sw x9, 124(x1)
    lw x9, 132(x1)
    ebreak
fault:
    ecall
