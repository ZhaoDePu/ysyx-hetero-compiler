module tb_q35_vc;
  reg clk=0;
  always #5 clk=~clk;
  reg rst=1,we=0,start=0;
  wire done,fault,valid,write;
  wire [7:0] slot;
  reg [8:0] addr=0,entry=0;
  reg [31:0] rom[0:31],data=0;
  reg [511:0] inp[0:8],exp[0:8];
  wire [511:0] out;
  integer mode,seen=0,off;
  string dir;
  a12_vc_wave2 dut(
    .clk(clk),.rst(rst),.cfg_we(we),.cfg_addr(addr),.cfg_data(data),
    .start(start),.entry(entry),.work_count(8'd1),.active_lanes(16'hffff),.work_bank(1'b0),
    .idle(),.done(done),.fault(fault),.io_valid(valid),.io_ready(1'b1),.io_write(write),
    .io_slot(slot),.io_index(),.io_read_data(inp[slot]),.io_write_data(out),
    .row_we(1'b0),.row_wr_addr(4'd0),.row_wr_data(512'd0),.row_rd_addr(4'd0),
    .fast_valid(1'b0),.fast_ready(),.fast_op(4'd0),.fast_fn(3'd0),.fast_bf16(2'd0),
    .fast_active(16'd0),.fast_a(512'd0),.fast_b(512'd0),.fast_out_valid(),.fast_out_ready(1'b1),
    .fast_y(),.fast_scalar(),.fast_squares(),.q16_sum(),.topk_clear(1'b0),.topk_take(1'b0),
    .topk_ready(),.topk_value(32'd0),.topk_index(16'd0),.topk_limit(7'd0),.topk_rd(6'd0),
    .topk_rd_value(),.topk_rd_index(),.topk_count());
  always @(posedge clk) if(!rst && valid && write) begin
    if ((mode==0 && slot!=4 && slot!=5) || (mode==1 && slot!=8) || (mode==2 && slot!=2))
      $fatal(1,"Unexpected output slot %d",slot);
    if(out!==exp[slot]) $fatal(1,"Q35 macro %d slot %d output mismatch",mode,slot);
    seen<=seen+1;
  end
  initial begin
    if (!$value$plusargs("vectors=%s",dir) || !$value$plusargs("mode=%d",mode) ||
        !$value$plusargs("entry=%d",off)) $fatal(1,"Missing arguments");
    entry=9'(off);
    $readmemh({dir,"/ucode.hex"},rom);
    $readmemh({dir,"/input.hex"},inp);
    $readmemh({dir,"/output.hex"},exp);
    repeat(3) @(negedge clk);
    rst=0;
    for(integer i=0;i<32;i=i+1) begin
      @(negedge clk); we=1; addr=9'(i); data=rom[i];
    end
    @(negedge clk); we=0; start=1;
    @(negedge clk); start=0;
    wait(done);
    if(fault || seen!=(mode==0 ? 2 : 1)) $fatal(1,"macro fault");
    $display("C26_VC_EXT_PASS macro=%0d lanes=16",mode);
    $finish;
  end
  initial begin #20000; $fatal(1,"timeout"); end
endmodule
