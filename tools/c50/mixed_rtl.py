"""Adapt only the signed testbench to carry real KV write beats across three jobs."""
import argparse
from pathlib import Path


SEQUENCE = r"""
    reg [127:0] carry[0:271];  // 4 x 1088 B, all captured from the DUT
    integer age=0,mode,keep,j,aw0,b0,reads0,bytes0,offset,bank=10;
    string dir;
    initial begin
        repeat (40) @(negedge tile_clk);
        hp_resetn=1;
        tile_resetn=1;
        rd(CTL+4,got); if(got!=32'h30002) $fatal(1,"ABI");
        rd(CTL+8,got); if(got!=32'hdcbf) $fatal(1,"CAP");
        rd(CTL+12,got); if(got!=32'h1d307077) $fatal(1,"BUILD");
        for(integer step=0;step<3;step=step+1) begin
            dir=$sformatf("step%0d/",step);
            $readmemh({dir,"case.hex"},setup);
            $readmemh({dir,"bases.hex"},base_words);
            $readmemh({dir,"tcm.hex"},image);
            $readmemh({dir,"input.hex"},input_words,0,setup[4]-1);
            $readmemh({dir,"hidden.hex"},gold_hidden,0,setup[4]-1);
            audit_case[0]=3;
            audit_case[1]=0;
            #0.001;
            ddr.load_fixture(dir);
            mode=step==1?1:2;
            keep=step==2?2:1;
            if(setup[5]!=age || setup[6]!=age || setup[7]!=keep ||
               setup[13]!=mode || ddr.wmap[0][127:64]!==base_words[6]+64'(1088*age) ||
               write_windows!=1 || write_beats!=68*keep)
                $fatal(1,"phase fixture shape");
            for(j=0;j<age*68;j=j+1) begin
                offset=ddr.lookup_read(49'(base_words[5]+64'(16*j)));
                if(offset<0 || ddr.source[offset]!==carry[j])
                    $fatal(1,"previous job KV != current job golden at beat %0d",j);
                ddr.source[offset]=carry[j];
            end
            for(j=0;j<4096;j=j+1) wr(CTL+40'h4000+40'(4*j),image[j]);
            for(j=0;j<setup[4];j=j+1) wr(BOND+40'h4000+40'(4*j),input_words[j]);
            for(j=0;j<7;j=j+1) begin
                wr(CTL+40'h40+40'(8*j),base_words[j][31:0]);
                wr(CTL+40'h44+40'(8*j),base_words[j][63:32]);
            end
            wr(CTL+40'h20,setup[5]);
            wr(CTL+40'h24,setup[6]);
            wr(CTL+40'h28,32'(bank));
            wr(CTL+40'h2c,32'd300000000+32'(80000*age*mode));
            wr(CTL+40'h1c,32'(step+1) | (32'(mode)<<20) |
                       (32'((1<<mode)-1)<<24) | (32'(!age)<<30) | (32'(keep)<<16) |
                       (32'(image[7][0])<<29));
            aw0=ddr.n_aw;
            b0=ddr.n_b;
            bytes0=ddr.bytes_written;
            reads0=history_reads;
            wr(CTL+40'h10,1);
            while(!irq) @(negedge tile_clk);
            rd(CTL+40'h14,status);
            rd(CTL+40'h18,ERR);
            rd(CTL+40'h104,cycles);
            if((status&32'h2f)!=32'h25 || ERR!=0 || status[15:8]!=8'(step+1) ||
               status[23:16]!=8'(keep) || ddr.n_aw-aw0!=ddr.n_b-b0 ||
               ddr.bytes_written-bytes0!=1088*keep || history_reads-reads0!=(age?1:0) ||
               ddr.protocol_aw+ddr.protocol_ar[0]+ddr.protocol_ar[1]+ddr.protocol_ar[2]!=0)
                $fatal(1,"step %0d status %h error %h AXI or history mismatch",step,status,ERR);
            for(j=0;j<setup[4];j=j+1) begin
                rd(BOND+40'h4000+40'(4*j),got);
                if(got!==gold_hidden[j]) $fatal(1,"step %0d L3 output word %0d",step,j);
            end
            for(j=0;j<68*keep;j=j+1) begin
                if(ddr.written[j]!==16'hffff) $fatal(1,"incomplete captured KV");
                carry[age*68+j]=ddr.captured[j];
            end
            wr(CTL+40'h10,8);
            bank=bank^15;
            rd(CTL+40'h28,got);
            if(got!=32'(bank)) $fatal(1,"target bank publish");
            $display("PASS C50_MIXED pos=%0d m=%0d committed=%0d history=%0d kv_bytes=%0d hidden_bytes=%0d cycles=%0d",
                      age,mode,keep,age,1088*keep,4*setup[4],cycles);
            age=age+keep;
        end
        if(start_count!=3 || age!=4) $fatal(1,"unexpected sequence length");
        $display("PASS C50_MIXED_NO_RESET real L3 and physical KV DDR writes carried across M2 M1 M2");
        $finish;
    end
"""


def bind(ddr, bench):
    start = ddr.index("    initial begin")
    end = ddr.index("    function automatic integer lookup_read", start)
    old = ddr[start:end]
    task = old.replace("    initial begin\n        #0.001;", "    task automatic load_fixture(input string dir);")
    for name in ("read-ranges.hex","read-beats.hex","write-ranges.hex","write-beats.hex"):
        task = task.replace(f'"{name}"',f'{{dir,"{name}"}}')
    ddr = ddr[:start] + "    reg [127:0] captured[0:WRITE_BEATS-1];\n" + task.rstrip()[:-3] + "endtask\n" + ddr[end:]
    needle = "                for(integer b=0;b<16;b=b+1) if(hp_wstrb[b]"
    if ddr.count(needle)!=1:
        raise ValueError("P6A write fixture drift")
    ddr = ddr.replace(needle,"                captured[write_mem]<=hp_wdata;\n"+needle)
    start = bench.index("    initial begin")
    end = bench.index("    always @(posedge tile_clk) if(tile_resetn)", start)
    bench = bench[:start] + SEQUENCE + bench[end:]
    bench = bench.replace(".CAPABILITIES(16'hdcbf))",
                          ".CAPABILITIES(16'hdcbf), .BUILD_HASH(32'h1d307077))")
    return ddr, bench


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("ddr",type=Path)
    p.add_argument("bench",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    ddr,bench=bind(a.ddr.read_text(),a.bench.read_text())
    (a.out/"mixed-ddr.sv").write_text(ddr)
    (a.out/"mixed-tile.sv").write_text(bench)
