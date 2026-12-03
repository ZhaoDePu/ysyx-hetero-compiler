"""C29 integrated full-Tile smoke using the first real W4 QKV stripe."""
import argparse
from pathlib import Path
import struct

from firmware.gen2_npc.build import link_text
from tools.c28.generate import emit_case,sha
from tools.c28.plan import DEFAULT_DDR,Layout
from tools.c29.sc_plan import A_BASE,SCRATCH_BASE,SC_RESULT,TC_PARTIAL,ProjectionPlan,with_addresses
from tools.c29.tma_blocks import Geometry,projection_blocks


def emit_probe(src,dst):
    text=src.read_text(encoding="utf-8")
    edits=[
        ("  reg rv=0,bv=0,put=0,cfg=0;",
         "  reg rv=0,bv=0,put=0,cfg=0, sc_prog=0;\n"
         "  reg [8:0] sc_pc;\n  reg [31:0] sc_word, sc_code[0:511];\n  integer n_sc;"),
        (".sc_prog_we(1'b0),.sc_prog_waddr(9'd0),.sc_prog_wdata(32'd0)",
         ".sc_prog_we(sc_prog),.sc_prog_waddr(sc_pc),.sc_prog_wdata(sc_word)"),
        ("    cfg=0;\n    repeat(16)",
         "    cfg=0;\n"
         "    fd=$fopen({path,\"/sc-nwords.txt\"},\"r\");\n"
         "    rc=$fscanf(fd,\"%d\",n_sc);\n"
         "    if(rc!=1 || n_sc<1 || n_sc>512) $fatal(1,\"SC fixture geometry\");\n"
         "    $fclose(fd);\n"
         "    $readmemh({path,\"/sc.hex\"},sc_code,0,n_sc-1);\n"
         "    for(integer i=0;i<n_sc;i=i+1) begin\n"
         "      sc_prog=1; sc_pc=9'(i); sc_word=sc_code[i];\n"
         "      @(negedge clk);\n"
         "    end\n"
         "    sc_prog=0;\n"
         "    repeat(16)")
    ]
    for old,new in edits:
        if text.count(old)!=1:
            raise ValueError(f"cannot locate frozen probe anchor: {old}")
        text=text.replace(old,new)
    dst.write_text(text,encoding="utf-8")


def contents(p):
    data=p.read_bytes()
    if len(data)%64:
        raise ValueError("fixture must align to SRAM line")
    return data


def lines(d,base,data):
    assert len(data)%64==0
    for i in range(0,len(data),64):
        d[base+i]=bytes(data[i:i+64])


def build(args):
    geo=Geometry(6144,2048,64,1)
    batches=list(projection_blocks(geo,64*1024,DEFAULT_DDR,0))[:2]
    assert sum(b.jobs for b in batches)>32
    sc=SCRATCH_BASE
    out=args.out
    sram={}
    initial=bytearray(256*1024)
    plan=ProjectionPlan(Layout.load(),DEFAULT_DDR)
    partials=contents(args.sc/"tc-f1-observed.bin")[:32*192]
    a8=contents(args.sc/"qkv-f1-a8.bin")
    scales=(args.sc/"qkv-f1-activation-fp16.bin").read_bytes()
    gold=contents(args.sc/"qkv-f1-golden.fp32")[:128]
    activ=b"".join(a8[p:p+8].ljust(64,b"\0") for p in range(0,len(a8),8))
    a_off,scale_off,header_off,y_off=0x20000,0x24000,0x28000,0x30000
    initial[a_off:a_off+len(activ)]=activ
    scale_lines=b"".join(scales[i:i+2].ljust(64,b"\0") for i in range(0,len(scales),2))
    initial[scale_off:scale_off+len(scale_lines)]=scale_lines
    header=struct.pack("<I",32).ljust(64,b"\0")
    initial[header_off:header_off+64]=header
    plan.tma("activation",0,a_off,A_BASE,len(activ))
    plan.tma("sc_header",1,header_off,sc,64)
    lines(sram,A_BASE,activ)
    lines(sram,sc,header)
    lines(sram,sc+TC_PARTIAL,partials)
    lines(sram,sc+SC_RESULT,gold)
    with args.weights.open("rb") as f:
        for block in batches:
            blob=bytearray(f.read(block.bytes))
            assert len(blob)==block.bytes
            initial[block.ddr_offset:block.ddr_offset+block.bytes]=blob
            plan.tma(f"weights{block.index}",block.queue,block.ddr_offset,block.local,block.bytes)
            jobs=list(block.jobs_from(geo))
            jobs=[entry for entry in jobs if entry["output_column"]==0]
            plan.stage_scales(f"scale{block.index}",block.queue,block.local+128,
                              scale_off+block.first_job*64,len(jobs),geo.job_bytes)
            for job in jobs:
                g=job["group_index"]
                i=job["activation_scale"]-block.local
                blob[i:i+64]=scale_lines[g*64:(g+1)*64]
                plan.tc(f"tc{g}",with_addresses(geo,job,A_BASE+g*512,sc))
            lines(sram,block.local,blob)
    plan.reduce("sc_reduce",sc,32)
    plan.tma("store_qkv",2,y_off,sc+SC_RESULT,len(gold))
    expected=bytearray(initial)
    expected[y_off:y_off+len(gold)]=gold
    emit_case(out,link_text(args.npc_object),[0],plan,initial,expected,sram,
              [{"offset":y_off,"bytes":len(gold),"sram_start":sc+SC_RESULT}],
              dict(kind="real W4 frozen TC->Bank3->G15D->ST",golden_bytes=len(gold),
                   partial_bytes=len(partials),source_weight_manifest=sha(args.weights.read_bytes())))
    kernel=(args.sc/"sc-reduce.bin").read_bytes()
    code=[i[0] for i in struct.iter_unpack("<I",kernel)]
    (out/"sc.hex").write_text("".join(f"{i:08x}\n" for i in code))
    (out/"sc-nwords.txt").write_text(f"{len(code)}\n")
    emit_probe(Path("tools/c28/tb_ladder.sv"),out/"sc_wave4_probe.sv")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("weights","sc","npc_object","out"):
        p.add_argument(key,type=Path)
    build(p.parse_args())


if __name__=="__main__":
    main()
