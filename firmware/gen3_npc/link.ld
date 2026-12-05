ENTRY(_start)
SECTIONS {
    . = 0x3280;
    .text : { *(.text.entry) *(.text .text.*) }
    .rodata : { *(.rodata .rodata.* .srodata .srodata.*) }
    .data : { *(.data .data.* .sdata .sdata.*) }
    .bss (NOLOAD) : { *(.bss .bss.* .sbss .sbss.* COMMON) }
    ASSERT(. <= 0x3b00, "NPC code/data crosses boot control")
    . = 0x3b00;
    .control (NOLOAD) : { KEEP(*(.control)) }
    ASSERT(. <= 0x3c00, "NPC control crosses reserved stack")
    /DISCARD/ : { *(.eh_frame*) *(.comment) }
}
