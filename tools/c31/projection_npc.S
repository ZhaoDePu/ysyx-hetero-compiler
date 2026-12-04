/* Gen2.1 board-loadable projection. TCM holds six descriptor templates.
 * x5 is the latest acknowledged TC sequence/ticket, x11=pair number,
 * x12=next weight DDR page, x13=number of 32-column output windows.
 * Each ACK is followed by true TC retirement before reuse of that bank.
 */
.option norvc
.option norelax
.text
.global _start
_start:
    lui x1, 0x10000
    addi x5,x0,0
    addi x11,x0,0
    addi x12,x0,1
    addi x15,x0,1024
    lw x13,384(x15)
    beq x13,x0,fault
    /* Activation DMA and dependence barrier. */
    addi x3,x15,0
    jal x8,plain
    addi x9,x0,1
    sw x9,124(x1)
    lw x9,132(x1)

    addi x3,x15,64
    jal x8,ld_patch
even:
    bltu x13,x12,even_tc
    addi x3,x15,128
    jal x8,ld_patch
even_tc:
    addi x3,x15,192
    jal x8,tc_patch
    jal x8,ack
    beq x5,x13,store
    bltu x13,x12,odd_tc
    addi x3,x15,64
    jal x8,ld_patch
odd_tc:
    addi x3,x15,256
    jal x8,tc_patch
    jal x8,ack
    beq x5,x13,store
    addi x11,x11,1
    jal x0,even
store:
    /* Each bounded VC descriptor must retire before the VQ watchdog.
       Issue the packed descriptor array without growing code per slice. */
    lw x10,388(x15)
    beq x10,x0,fault
    addi x3,x15,392
vc_next:
    jal x8,plain
    addi x3,x3,64
    addi x10,x10,-1
    bne x10,x0,vc_next
    addi x9,x0,16
    sw x9,124(x1)
    lw x9,132(x1)
    addi x3,x15,320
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
    addi x4,x12,0
    addi x6,x0,0
    addi x12,x12,1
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
    lw x9,36(x3)
    sw x9,108(x1)
    sw x0,112(x1)
    sw x0,116(x1)
    sw x0,120(x1)
    sw x0,100(x1)
    jalr x0,0(x8)
ack:
    lw x9,0x88(x1)
    andi x9,x9,1
    beq x9,x0,ack
    lw x4,0x90(x1)
    lw x6,0x94(x1)
    lw x9,0x8c(x1)
    lw x7,0x90(x1)
    bne x4,x7,ack
    lw x7,0x94(x1)
    bne x6,x7,ack
    addi x5,x5,1
    bne x5,x6,fault
    sw x4,0x98(x1)
    sw x6,0x9c(x1)
    addi x9,x0,3
    sw x9,96(x1)
    sw x5,124(x1)
    lw x9,128(x1)
    jalr x0,0(x8)
