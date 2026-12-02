module tb_dequant;
  reg clk=0;
  always #5 clk=~clk;
  reg rst=1,we=0,start=0;
  wire idle,done,fault,valid,write;
  wire [7:0] slot;
  reg [8:0] addr=0;
  reg [31:0] data=0,rom[0:5];
  reg [511:0] in_data;
  wire [511:0] out_data;
  string image;
  integer seen=0;
  localparam integer SCALE=193;
  a12_vc_wave2 dut(
    .clk(clk),.rst(rst),.cfg_we(we),.cfg_addr(addr),.cfg_data(data),
    .start(start),.entry(9'd0),.work_count(8'd1),.active_lanes(16'hffff),.work_bank(1'b0),
    .idle(idle),.done(done),.fault(fault),.io_valid(valid),.io_ready(1'b1),
    .io_write(write),.io_slot(slot),.io_index(),.io_read_data(in_data),.io_write_data(out_data),
    .row_we(1'b0),.row_wr_addr(4'd0),.row_wr_data(512'd0),.row_rd_addr(4'd0),
    .fast_valid(1'b0),.fast_ready(),.fast_op(4'd0),.fast_fn(3'd0),.fast_bf16(2'd0),
    .fast_active(16'd0),.fast_a(512'd0),.fast_b(512'd0),.fast_out_valid(),.fast_out_ready(1'b1),
    .fast_y(),.fast_scalar(),.fast_squares(),.q16_sum(),.topk_clear(1'b0),.topk_take(1'b0),
    .topk_ready(),.topk_value(32'd0),.topk_index(16'd0),.topk_limit(7'd0),
    .topk_rd(6'd0),.topk_rd_value(),.topk_rd_index(),.topk_count());
  always @* begin
    in_data=0;
    if(slot==1) in_data[31:0]=SCALE;
    else for(integer i=0;i<16;i=i+1) in_data[32*i+:32]=32'(i-8);
  end
  always @(posedge clk) if(!rst && valid && write) begin
    if(slot!=2) $fatal(1,"incorrect result slot");
    for(integer i=0;i<16;i=i+1)
      if(out_data[32*i+:32]!==32'((i-8)*SCALE)) $fatal(1,"wrong dequant at %0d",i);
    seen<=seen+1;
  end
  initial begin
    if(!$value$plusargs("image=%s",image)) $fatal(1,"no microcode");
    $readmemh(image,rom);
    repeat(3) @(negedge clk);
    rst=0;
    for(integer i=0;i<6;i=i+1) begin
      @(negedge clk); we=1; addr=9'(i); data=rom[i];
    end
    @(negedge clk); we=0; start=1;
    @(negedge clk); start=0;
    wait(done);
    if(fault || seen!=1) $fatal(1,"bad completion");
    $display("C25_VC_DEQUANT_Q16_PASS");
    $finish;
  end
  initial begin #15000; $fatal(1,"timeout"); end
endmodule
