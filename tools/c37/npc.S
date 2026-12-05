/* RV32E scheduler. TCM templates use the read-only NPC fetch bridge. */
.option norvc
.option norelax
.text
.global _start
.macro byte dst,tmp
#if defined(C40_NPC) && !defined(C41_ASIC_WORD)
    lbu \dst,0(x3)
#else
    andi \tmp,x3,-4
    lw \dst,0(\tmp)
    andi \tmp,x3,3
    slli \tmp,\tmp,3
    srl \dst,\dst,\tmp
    andi \dst,\dst,255
#endif
    addi x3,x3,1
.endm
.macro fence mask
    addi x10,x0,\mask
    sw x10,124(x1)
    lw x10,132(x1)
.endm

_start:
    lui x2,4
    lui x10,0
    addi x10,x10,0
    addi x2,x10,0
    lui x1,0x10000
    lw x10,16(x1)
    andi x10,x10,992
    addi x6,x0,992
    bne x10,x6,fault
    lw x10,0(x2)
    lui x6,0x50373
    addi x6,x6,835
    bne x10,x6,fault
    lw x10,68(x2)
#ifdef C37_CONTEXT
    addi x6,x0,128
    bgeu x10,x6,fault
#else
    bne x10,x0,fault
#endif
#ifdef C37_L3_PROBE
    addi x15,x0,3
#elif defined(C41_HEAD_PROBE)
    addi x15,x0,24
#else
    addi x15,x0,0
#endif
    addi x5,x0,0
next_layer:
    addi x13,x0,0
    addi x11,x0,0
    addi x10,x0,24
    beq x15,x10,head
    lw x6,4(x2)
    slli x12,x15,4
    add x12,x12,x6
    lw x10,64(x12)
    andi x12,x10,255
    bne x12,x15,fault
    srli x10,x10,8
    andi x10,x10,255
    beq x10,x0,linear
    addi x6,x0,1
    bne x10,x6,fault
#ifdef C37_CONTEXT
    lw x10,68(x2)
    beq x10,x0,attention_template
    addi x13,x0,-1
    addi x14,x0,0
#ifdef C41_HISTORY
    lw x14,84(x2)
    bltu x10,x14,fault
    beq x10,x14,attention_template
#endif
history_template:
    lw x3,72(x2)
    jal x0,next
attention_template:
    addi x13,x0,0
#endif
    lw x3,20(x2)
    jal x0,next
linear:
    lw x3,16(x2)
    jal x0,next
head:
    lw x3,24(x2)
next:
    byte x10,x6
    beq x10,x0,layer_done
    addi x6,x0,128
    bgeu x10,x6,decode_kind
    andi x6,x10,96
    bne x6,x0,fault
    sw x10,124(x1)
    lw x10,132(x1)
    jal x0,next
decode_kind:
#ifdef C41_FAST_GQA
    addi x6,x0,140
    beq x10,x6,gqa_run
#endif
#ifdef C38_TURBO
    addi x6,x0,139
    beq x10,x6,hot_run
#endif
#ifdef C37_CONTEXT
    addi x6,x0,138
    beq x10,x6,position_repeat
#endif
    addi x6,x0,133
    beq x10,x6,repeat
    addi x6,x0,134
    beq x10,x6,repeat
    addi x6,x0,135
    bgeu x10,x6,publish
    jal x4,push
    jal x0,next
publish:
    addi x6,x0,135
    beq x10,x6,publish_token
    jal x4,push
    jal x4,ack
    jal x0,next
publish_token:
    jal x4,push
    jal x4,ack
    lui x6,0x3d
    addi x6,x6,-1536
    bgeu x10,x6,fault
    jal x0,next
#ifdef C37_CONTEXT
position_repeat:
    addi x14,x3,0
    lw x13,68(x2)
    bne x13,x0,repeat_active
    /* The positional repeat is a no-op at pos=0. Consume the template only. */
    addi x3,x14,1
    jal x9,value
    addi x13,x0,3
skip_command:
    byte x10,x6
    byte x8,x6
skip_field:
    beq x8,x0,skip_tail
    andi x6,x8,1
    beq x6,x0,skip_value
    jal x9,value
skip_value:
    srli x8,x8,1
    jal x0,skip_field
skip_tail:
    addi x13,x13,-1
    bne x13,x0,skip_command
    jal x0,next
#endif
repeat:
    addi x14,x3,0
    byte x13,x6
    beq x13,x0,fault
#ifdef C37_CONTEXT
repeat_active:
#endif
    addi x11,x0,0
repeat_next:
    addi x3,x14,1
    jal x9,value
    beq x10,x0,fault
    andi x6,x10,63
    bne x6,x0,fault
    byte x10,x6
    jal x4,push
    byte x10,x6
    jal x4,push
    fence 3
    byte x10,x6
    addi x6,x0,131
    bne x10,x6,repeat_vc
    jal x4,push
    jal x4,ack
    fence 8
    jal x0,repeat_tail
repeat_vc:
    jal x4,push
    fence 16
repeat_tail:
    addi x13,x13,-1
    beq x13,x0,repeat_done
    addi x3,x14,1
    jal x9,value
    add x11,x11,x10
    jal x0,repeat_next
repeat_done:
    addi x11,x0,0
    jal x0,next
layer_done:
    fence 31
#ifdef C37_CONTEXT
    addi x6,x0,-1
    bne x13,x6,advance_layer
    addi x14,x14,1
    lw x10,68(x2)
    bltu x14,x10,history_template
    jal x0,attention_template
advance_layer:
#endif
#if defined(C37_L3_PROBE) || defined(C38_L0_PROBE)
    jal x0,done
#endif
    addi x10,x0,24
    beq x15,x10,done
    addi x15,x15,1
    jal x0,next_layer
done:
    ebreak
fault:
    ecall
    jal x0,fault

/* x10 receives a dictionary word, x9 returns, x3 advances. */
value:
    byte x10,x6
    addi x6,x0,255
    bne x10,x6,value_load
    byte x12,x6
    byte x10,x6
    slli x10,x10,8
    or x10,x10,x12
value_load:
    lw x6,12(x2)
    bgeu x10,x6,fault
    slli x10,x10,2
    lw x6,8(x2)
    add x10,x10,x6
    lw x10,0(x10)
    jalr x0,0(x9)

/* Set the queue before writing its sticky descriptor registers. */
push:
    addi x6,x0,132
    bgeu x10,x6,push_vc
    addi x10,x10,-128
    sw x10,96(x1)
    addi x6,x0,3
    beq x10,x6,push_tc
    byte x7,x6
    andi x6,x7,1
    addi x10,x0,0
    beq x6,x0,addr
    jal x9,value
addr:
    jal x9,relocate
    sw x10,64(x1)
    andi x6,x7,2
    addi x10,x0,0
    beq x6,x0,addr_hi
    jal x9,value
addr_hi:
    lw x6,36(x2)
    or x10,x10,x6
    sw x10,68(x1)
    srli x8,x7,2
    addi x7,x1,72
    jal x0,push_word
push_tc:
    byte x8,x6
    addi x7,x1,64
    jal x0,tc_word
push_vc:
    addi x10,x0,4
    sw x10,96(x1)
    byte x8,x6
    addi x7,x1,64
push_word:
    andi x6,x8,1
    addi x10,x0,0
    beq x6,x0,push_store
    jal x9,value
push_store:
#ifdef C40_COLD
    /* For pos=0 the runtime has cleared the DN pool. The alternate macro
     * substitutes only recurrence entry 256, keeping the generic code. */
    addi x6,x1,64
    bne x7,x6,c40_store
    andi x12,x10,511
    addi x6,x0,256
    bne x12,x6,c40_store
    lw x6,68(x2)
    bne x6,x0,c40_store
    ori x10,x10,64
c40_store:
#endif
    sw x10,0(x7)
    addi x7,x7,4
    srli x8,x8,1
    addi x6,x1,96
    bne x7,x6,push_word
    jal x0,pushed
tc_word:
    andi x6,x8,1
    addi x10,x0,0
    beq x6,x0,tc_store
    jal x9,value
tc_store:
    addi x6,x1,76
    bne x7,x6,tc_write
    beq x13,x0,tc_write
    /* The repeat count is word-aligned before byte extraction. x3 stays live. */
    andi x6,x14,-4
    lw x12,0(x6)
    andi x6,x14,3
    slli x6,x6,3
    srl x12,x12,x6
    andi x12,x12,255
    sub x12,x12,x13
    add x10,x10,x12
tc_write:
    sw x10,0(x7)
    addi x7,x7,4
    srli x8,x8,1
    addi x6,x1,96
    bne x7,x6,tc_word
pushed:
#ifndef C40_NPC
    sw x0,108(x1)
    sw x0,112(x1)
    sw x0,116(x1)
    sw x0,120(x1)
#endif
    /* Generic CONTROL supplies no waits. Hot TC rewrites both live slots. */
    sw x0,100(x1)
    jalr x0,0(x4)

ack:
    lw x10,136(x1)
    andi x10,x10,1
    beq x10,x0,ack
    lw x6,144(x1)
    lw x12,148(x1)
    lw x10,140(x1)
    lw x7,144(x1)
    bne x6,x7,ack
    lw x7,148(x1)
    bne x12,x7,ack
    addi x5,x5,1
    bne x5,x12,fault
    sw x6,152(x1)
    sw x12,156(x1)
    jalr x0,0(x4)

/* TMA relocations use selector in bits 30:26 and 64-B offset in bits 25:0. */
relocate:
    slli x8,x10,6
    srli x10,x10,26
    addi x6,x0,1
    bltu x10,x6,r_constant
    beq x10,x6,r_scratch
    addi x6,x0,4
    bltu x10,x6,r_hidden
    addi x6,x0,8
    bltu x10,x6,r_state
    addi x6,x0,10
    bltu x10,x6,r_cache
    addi x6,x0,18
#ifdef C37_CONTEXT
    bgeu x10,x6,r_extra
#else
    bgeu x10,x6,fault
#endif
    addi x10,x10,-10
    slli x10,x10,4
    lw x12,4(x2)
    addi x6,x0,24
    beq x15,x6,r_tied
    slli x6,x15,4
    add x6,x6,x12
    lw x6,64(x6)
    srli x6,x6,16
    jal x0,r_matrix
r_tied:
    lw x6,48(x12)
r_matrix:
    slli x6,x6,4
    add x10,x10,x6
    lw x6,12(x12)
    add x10,x10,x6
    add x10,x10,x12
    lw x10,0(x10)
    jal x0,r_finish
r_constant:
    slli x10,x15,20
    lw x6,40(x2)
    add x10,x10,x6
    jal x0,r_finish
r_scratch:
    lw x10,44(x2)
    jal x0,r_finish
r_hidden:
    xor x10,x10,x15
    andi x10,x10,1
    slli x10,x10,2
    add x10,x10,x2
    lw x10,48(x10)
    jal x0,r_finish
r_state:
    andi x6,x10,1
    slli x6,x6,20
    add x8,x8,x6
    srli x10,x10,1
    andi x10,x10,1
    lw x6,64(x2)
    xor x10,x10,x6
    beq x10,x0,r_state0
    lui x6,0x1344
    add x8,x8,x6
r_state0:
    lw x12,4(x2)
    slli x6,x15,4
    add x12,x12,x6
    lw x12,72(x12)
    srli x12,x12,16
    slli x10,x12,20
    slli x6,x12,16
    add x10,x10,x6
    slli x6,x12,13
    add x10,x10,x6
    lw x6,56(x2)
    add x10,x10,x6
    jal x0,r_finish
r_cache:
#ifdef C37_CONTEXT
    addi x6,x0,8
    beq x10,x6,history_record
    lw x10,68(x2)
    jal x0,kv_offset
history_record:
    addi x10,x14,0
kv_offset:
    slli x6,x10,10
    add x8,x8,x6
    slli x6,x10,6
    add x8,x8,x6
#endif
    lw x12,4(x2)
    slli x6,x15,4
    add x12,x12,x6
    lw x12,72(x12)
    srli x12,x12,16
    slli x10,x12,17
    slli x6,x12,13
    add x10,x10,x6
    lw x6,60(x2)
    add x10,x10,x6
#ifdef C37_CONTEXT
    jal x0,r_finish
r_extra:
    addi x6,x0,28
    beq x10,x6,r_theta
    addi x6,x0,20
    bltu x10,x6,fault
    addi x6,x0,24
    bgeu x10,x6,r_view_read
    addi x10,x10,-20
    slli x6,x14,10
    add x8,x8,x6
    jal x0,r_view
r_view_read:
    addi x10,x10,-24
r_view:
    slli x10,x10,17
#ifdef C41_HISTORY
    lw x12,4(x2)
    slli x6,x15,4
    add x12,x12,x6
    lw x12,72(x12)
    srli x12,x12,16
    slli x12,x12,19
    add x10,x10,x12
#endif
    lui x6,0x300
    add x10,x10,x6
    lw x6,44(x2)
    add x10,x10,x6
    jal x0,r_finish
r_theta:
    lw x10,68(x2)
    slli x10,x10,7
    lw x6,76(x2)
    add x10,x10,x6
#endif
r_finish:
    add x10,x10,x8
    add x10,x10,x11
    lw x6,28(x2)
    bgeu x10,x6,fault
    lw x6,32(x2)
    add x10,x10,x6
    jalr x0,0(x9)

#ifdef C38_TURBO
#include "../c38/hot.inc"
#endif


#ifdef C41_FAST_GQA
#include "../c41/gqa.inc"
#endif
