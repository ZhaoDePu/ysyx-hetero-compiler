#include <stdint.h>

/* Gen3 v3.2 §9; the board provides the byte addresses in this NOLOAD page. */
struct binding {
    uint32_t magic, mmio_base, disp_start_reg, disp_status_reg, disp_cancel_reg;
    uint32_t mbx_base, expected_abi, required_caps, timeout_cycles;
    uint32_t reserved[9];
};
typedef char binding_is_72_bytes[sizeof(struct binding)==72 ? 1 : -1];
volatile struct binding control __attribute__((section(".control")));

static uint32_t read32(uint32_t addr) { return *(volatile uint32_t *)(uintptr_t)addr; }
static void write32(uint32_t addr,uint32_t v) { *(volatile uint32_t *)(uintptr_t)addr=v; }

void g3_npc(void)
{
    const volatile uint32_t *const image=(const volatile uint32_t *)(uintptr_t)0;
    if(control.magic!=UINT32_C(0x32424e47) || control.expected_abi!=UINT32_C(0x00030002))
        return;
    const uint32_t base=control.mmio_base;
    if(read32(base)!=UINT32_C(0x5a313547) || read32(base+4)!=control.expected_abi ||
       (read32(base+8)&control.required_caps)!=control.required_caps ||
       image[0]!=UINT32_C(0x434d3347) ||
       (image[1]!=UINT32_C(0x00030001) && image[1]!=UINT32_C(0x00030002)))
        return;
    const uint32_t initial=read32(control.disp_status_reg);
    if(!(initial&6u)) return;
    const uint32_t epoch=read32(base+28)&255u;
    for(uint32_t left=control.timeout_cycles;left;left--) {
        const uint32_t status=read32(control.disp_status_reg);
        if(status&8u) break;
        if((status&36u)==36u && ((status>>8)&255u)==epoch) {
            const uint32_t mbx=read32(control.mbx_base);
            if((mbx>>31) && ((mbx>>8)&255u)==epoch) return;
        }
    }
    write32(control.disp_cancel_reg,2);
}
