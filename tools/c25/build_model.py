"""Compile isolated Gen2 model reference using the existing Q16 graph and KV8."""
import argparse
from pathlib import Path
import re
import subprocess
from tools.c24.build_references import replace


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    src=Path("runtime/c23_qwen15b.c").read_text()
    src=replace(src,"LAYERS = 28, HIDDEN = 1536, INTER = 8960, HEADS = 12, DIM = 128,",
                "LAYERS = CFG_LAYERS, HIDDEN = CFG_HIDDEN, INTER = CFG_INTER, HEADS = CFG_HEADS, DIM = CFG_DIM,")
    src=replace(src,"*packed, *scale, *bias;", "*packed, *scale, *bias, *zero;")
    src=replace(src,"unsigned rows, cols, bits;", "unsigned rows, cols, bits, fmt, group;")
    src=replace(src,"unsigned position;", "unsigned position, group, fmt, probe_layers;")
    src=replace(src,"    const uint8_t *scale = take(m, elements / P22_GROUP * 4);",
                "    const uint8_t *scale = take(m, elements / m->group * (m->fmt==1 ? 2 : 1));"
                "\n    const uint8_t *zero = m->fmt==1 ? take(m, elements/m->group) : NULL;")
    src=replace(src,"{packed, scale, NULL, rows, cols, bits}", "{packed, scale, NULL, zero, rows, cols, bits, m->fmt, m->group}")
    src=replace(src,"packed && w->scale &&", "packed && w->scale && (m->fmt!=1 || zero) &&")
    src=replace(src,"const unsigned words[] = {1,64,","const unsigned words[] = {1,0,")
    src=replace(src,'YSQ15B\\0','VPKG2QW')
    src=replace(src,"        if (u32(m->image + 8 + 4 * i) != words[i])",
                "        if (i!=1 && u32(m->image + 8 + 4 * i) != words[i])")
    src=replace(src,"const unsigned head_bits = u32(m->image + 48);",
                "const unsigned head_bits = 4;\n    m->group=u32(m->image+12);\n    m->fmt=u32(m->image+48);")
    src=replace(src,"(head_bits != 4 && head_bits != 8)","!((m->fmt==1 && m->group==64) || (m->fmt==2 && m->group==32))")
    start=src.index("typedef struct {\n    int8_t code")
    end=src.index("static void residual",start)
    src=src[:start]+'#include "model_math.inc"\n\n'+src[end:]
    src=replace(src, "    embed(&m->tied, token, m->x);\n    for (unsigned i = 0; i < LAYERS; ++i) {",
                "    embed(&m->tied, token, m->x);\n    const unsigned layers=m->probe_layers ? m->probe_layers : LAYERS;"
                "\n    for (unsigned i = 0; i < layers; ++i) {")
    src=re.sub(r"a8\(&a, ([^;]+)\);",r"a8(&a, \1,m->group);",src)
    src+="""
int q15_probe_layer0(model *m,int32_t *hidden,uint8_t *kv)
{
    if (!m || !hidden || !kv || !m->position) return -1;
    memcpy(hidden,m->x,sizeof m->x);
    memcpy(kv,m->cache+(size_t)(m->position-1)*STRIDE,STRIDE);
    return 0;
}

int q15_probe_enable(model *m)
{
    if (!m || m->position) return -1;
    m->probe_layers=1;
    return 0;
}

int q15_rewind(model *m, unsigned pos)
{
    if (!m || pos>m->position) return -1;
    m->position=pos;
    return 0;
}
"""
    temp=a.out/"model.c"
    temp.write_text(src)
    keys=("LAYERS","HIDDEN","INTER","HEADS","DIM")
    for tag, values in ((5,(24,896,4864,14,64)),(15,(28,1536,8960,12,128))):
        subprocess.run(["gcc","-O3","-mavx2","-std=c99","-ffp-contract=off","-Wall","-Wextra","-Werror",
                        "-shared","-fPIC","-Iruntime","-Itools/c25",
                        *[f"-DCFG_{k}={v}" for k,v in zip(keys,values)],str(temp),
                        "runtime/p22_contract/p22_vc.c","-o",str(a.out/f"q{tag}.so")],check=True)


if __name__=="__main__":
    main()
