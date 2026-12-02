"""Adapt the read-only Stage 0 AXI/Bond bench to boot the actual C25 binary."""
import argparse
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage0",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    source=(a.stage0/"test/tb_tile.sv").read_text()
    declaration=source[:source.index("  always @(posedge clk) if(!rst)")]
    declaration=declaration.replace("module tb_tile;", "module tb_c25_tile;")
    declaration=declaration.replace("program_words [0:127]", "program_words [0:4095]")
    declaration=declaration.replace(".mpu_base(384'd0),.mpu_limit(384'hffff)",".mpu_base(384'h800000000),.mpu_limit(384'h800010000)")
    start=source.index("  task put_line")
    stop=source.index("  initial begin",start)
    put=source[start:stop]
    body="""
  string path;
  integer bytes;
  always @(posedge clk) if(!rst) begin
    if(arvalid) begin
      if(araddr!=48'h800000000) $fatal(1,"unexpected load address");
      rid<=arid; seen_ar<=1;
    end
    if(awvalid) begin
      if(awaddr!=48'h800000040 || !seen_local_write) $fatal(1,"store address or premature issue");
      seen_aw<=1;
    end
    if(wvalid) begin
      if(wdata!==GOLD) $fatal(1,"wrong loopback data");
      seen_w<=1;
    end
    if(bvalid && bready) seen_b<=1;
    if(wr_en[15:0]!=0 && active) begin
      if(wr_en[15:0]!==16'hffff || wr_data[511:0]!==GOLD) $fatal(1,"wrong SRAM data");
      seen_local_write<=1;
    end
  end
  initial begin
    if(!$value$plusargs("firmware=%s",path) || !$value$plusargs("bytes=%d",bytes)) $fatal(1,"image required");
    $readmemh(path,program_words,0,bytes/4-1);
    repeat(3) @(negedge clk); rst=0;
    repeat(2) @(negedge clk);
    for(integer i=0;i<(bytes+63)/64;++i) begin
      line=0;
      for(integer j=0;j<16;++j) if(i*16+j<bytes/4) line[j*32+:32]=program_words[i*16+j];
      put_line(22'(64*i),line,0);
    end
    @(negedge clk); start=1;
    @(negedge clk); start=0;
    wait(seen_ar);
    @(negedge clk); rvalid=1; rdata=GOLD;
    while(!rready) @(negedge clk);
    @(negedge clk); rvalid=0;
    wait(seen_aw && seen_w);
    repeat(70) @(negedge clk);
    if(irq) $fatal(1,"completed before AXI B retirement");
    bvalid=1; @(negedge clk); bvalid=0;
    wait(irq);
    if(!seen_b || fault || timeout_irq) $fatal(1,"invalid retirement");
    $display("C25_NPC_TMA_BOND_REAL_TILE_PASS 64B loopback delayed B");
    $finish;
  end
  initial begin #300000; $fatal(1,"timeout"); end
endmodule
"""
    a.output.write_text(declaration+put+body)


if __name__=="__main__":
    main()
