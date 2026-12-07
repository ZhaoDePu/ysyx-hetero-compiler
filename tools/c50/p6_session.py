"""Run the C49 production-runtime transaction fixture with the P6A contract."""
import argparse
from pathlib import Path


def adapt(s):
    replacements = (
        ('    unsigned phased,expect_tap,bad_result;', '    unsigned phased,expect_tap,bad_result,kv_publishes,repair_ready;'),
        ('assert(m==1 && prefix==1 && pos && ctx==(commands==16?pos-1:(uint32_t)(pos>1)));',
         '''assert(m==1 && prefix==1 && pos && ctx==pos-1);

        if(commands==9){
            assert((r[(G44_TCM+288)/4]&65535u)==0x0104u);
            f->repair_ready=1;
        }'''),
        ('const struct g44_span span=f->official->layout.region[G48_KV1];',
         '''const uint64_t kv=(uint64_t)r[(G44_BASE+8*G44_KV1+4)/4]<<32 |
                          r[(G44_BASE+8*G44_KV1)/4];
        assert(kv==f->official->layout.region[G48_KV0+(f->official->kv_bank^1u)].addr);'''),
        ('(span.addr-f->official->io->pool.address)+pos*KV_RECORD;',
         '(kv-f->official->io->pool.address)+pos*KV_RECORD;'),
        ('    r[at/4]=value;\n    if(at==G44_CTRL', '''    if(at==G44_BANK && f->repair_ready){
        assert((r[at/4]^value)==12u);
        f->repair_ready=0;
        assert((r[G44_STATUS/4]&(G44_DONE|G44_ALL_B|G44_FAULT))==(G44_DONE|G44_ALL_B));
        assert((r[at/4]&3)==(value&3));
        assert(r[(G44_BASE+8*G44_STATE0)/4]==
               (uint32_t)f->official->pfx.banks[f->official->pfx.active].addr);
        f->kv_publishes++;
    }
    r[at/4]=value;
    if(at==G44_CTRL'''),
        ('const uint64_t off=o->layout.region[G48_KV0].addr-o->io->pool.address;',
         'const uint64_t off=draft_kv_offset(o,o->kv_bank);'),
        ('    assert(base[off+n*KV_RECORD]==0);\n',''),
        ('0x5cbf','0xdcbf'),
        ('P5M2_BUILD','P6A_BUILD'),
        ('    assert(!munmap(pool,span)', '''    assert(f.kv_publishes==f.repairs);
    assert(!munmap(pool,span)'''),
        ('SLVERR draft isolation\\n', 'SLVERR draft isolation, P6A KV-only selective publish\\n'),
    )
    for before, after in replacements:
        if before not in s:
            raise ValueError(f"Unexpected C49 fixture: {before}")
        s=s.replace(before,after)
    marker="    assert(effective_mtp(&opt,caps,P6A_BUILD)==2);"
    if s.count(marker)!=1:
        raise ValueError("missing capability test")
    return s.replace(marker,marker+"""
    assert(!official_build(0x5cbf,P6A_BUILD,2));
    assert(!official_build(0xdcbf,P5M2_BUILD,2));
    assert(!official_build(0xdcbf,0x11223344,2));
    assert(official_build(0x5cbf,P5M2_BUILD,2));""")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(adapt(a.source.read_text()))
