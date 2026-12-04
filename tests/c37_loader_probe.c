#include "../tools/c30/loader_core.h"
#include <assert.h>
int main(void)
{
    assert(c30_select_plan(C30_MAGIC, 0x20002, 0x1ff7, 0x1f77) == C30_GEN22);
    assert(c30_select_plan(C30_MAGIC, 0x20002, 0x1f7f, 0x1f77) == C30_GEN22);
    assert(c30_select_plan(C30_MAGIC, 0x20003, 0x1fff, 0x1f77) == C30_GEN22);
    assert(c30_select_plan(C30_MAGIC, 0x20001, 0xff, 0xff) == C30_P2C);
    assert(c30_select_plan(C30_MAGIC, 0x20001, 0xff, 0x1f77) == C30_AUTO);
    assert(c30_select_plan(C30_MAGIC, 0x20002, 0x0ff7, 0x1f77) == C30_AUTO);
    assert(c30_select_plan(C30_MAGIC, 0x20001, 0x1ff7, 0x1f77) == C30_AUTO);
    assert(c30_select_plan(C30_MAGIC, 0x10001, 0x1ff7, 0x1f77) == C30_AUTO);
    assert(c30_select_plan(0, 0x20002, 0x1ff7, 0x1f77) == C30_AUTO);
    return 0;
}
