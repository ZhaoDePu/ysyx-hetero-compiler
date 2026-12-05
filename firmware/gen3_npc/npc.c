#include <stdint.h>

/* Transport binding, not silicon MMIO offsets: physical integration supplies
 * the addresses of the dispatcher registers and configures PC = 0x3280.
 * The dispatcher itself fetches the immutable program from TCM address 0. */
struct binding {
    uint32_t seal, budget;
    uint32_t magic, abi, capabilities;
    uint32_t state, start, cancel, epoch, mailbox, ack;
    uint32_t idle, irq, fault, writes_drained;
    uint32_t result, observed_epoch, exit_code;
};
volatile struct binding control __attribute__((section(".control")));

static uint32_t read32(uint32_t addr) { return *(volatile uint32_t *)(uintptr_t)addr; }
static void write32(uint32_t addr,uint32_t v) { *(volatile uint32_t *)(uintptr_t)addr=v; }

void g3_npc(void)
{
    const volatile uint32_t *const h=(const volatile uint32_t *)(uintptr_t)0;
    if(control.seal!=UINT32_C(0x4e503331)) return;
    control.exit_code=1;
    if(read32(control.magic)!=UINT32_C(0x5a313547) || read32(control.abi)!=UINT32_C(0x00030001)
       || h[0]!=UINT32_C(0x434d3347) || h[1]!=UINT32_C(0x00030001)) return;
    uint32_t caps=read32(control.capabilities), flags=h[7];
    if((caps&63u)!=63u || (flags&~7u) || (flags&1u && !(caps&2048u))
       || (flags&2u && !(caps&64u)) || (flags&4u && !(caps&128u))) return;
    if (!(read32(control.state)&control.idle)) return;
    uint32_t old_epoch=read32(control.epoch);
    __asm__ volatile("fence iorw,iorw" ::: "memory");
    write32(control.start,1);
    for(uint32_t i=0;i<control.budget;i++){
        uint32_t status=read32(control.state);
        if(status&control.fault) break;
        if((status&(control.irq|control.writes_drained))==(control.irq|control.writes_drained)
           && read32(control.epoch)!=old_epoch){
            control.observed_epoch=read32(control.epoch);
            control.result=read32(control.mailbox);
            write32(control.ack,1);
            control.exit_code=0;
            return;
        }
    }
    write32(control.cancel,1);
    control.exit_code=2;
}
