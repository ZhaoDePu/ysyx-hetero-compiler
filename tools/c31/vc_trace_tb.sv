
// Capture native VC I/O transactions without changing or instrumenting the RTL.
module c31_vc_trace_tb;
  reg clk=0;
  always #5 clk=~clk;
  reg rst=1,cfg_we=0,start=0;
  reg [8:0] cfg_addr=0;
  reg [31:0] cfg_data=0;
  reg [7:0] count=0;
  wire idle,done,fault,io_valid,io_write;
  wire [7:0] io_slot;
  wire [13:0] io_index;
  wire [511:0] out;
  reg [31:0] code[0:511];
  reg [511:0] memory[0:4095];
  int outer_shift=0;
  wire [13:0] logical_row=({6'd0,io_index[13:6]}<<outer_shift)+{8'd0,io_index[5:0]};
  wire [11:0] line={io_slot[3:0],logical_row[7:0]};
  integer fd,writes=0,reads=0,cycles=0,count_arg,code_len,expected;
  string folder,trace;
  a12_vc_wave2 dut(
    .clk(clk),.rst(rst),.cfg_we(cfg_we),.cfg_addr(cfg_addr),.cfg_data(cfg_data),
    .start(start),.entry(9'd0),.work_count(count),.active_lanes(16'hffff),.work_bank(1'b0),
    .idle(idle),.done(done),.fault(fault),.io_valid(io_valid),.io_ready(1'b1),.io_write(io_write),
    .io_slot(io_slot),.io_index(io_index),.io_read_data(memory[line]),.io_write_data(out),
    .row_we(1'b0),.row_wr_addr(4'd0),.row_wr_data(512'd0),.row_rd_addr(4'd0),
    .fast_valid(1'b0),.fast_ready(),.fast_op(4'd0),.fast_fn(3'd0),.fast_bf16(2'd0),
    .fast_active(16'd0),.fast_a(512'd0),.fast_b(512'd0),.fast_out_valid(),.fast_out_ready(1'b1),
    .fast_y(),.fast_scalar(),.fast_squares(),.q16_sum(),.topk_clear(1'b0),.topk_take(1'b0),
    .topk_ready(),.topk_value(32'd0),.topk_index(16'd0),.topk_limit(7'd0),.topk_rd(6'd0),
    .topk_rd_value(),.topk_rd_index(),.topk_count());
  always @(posedge clk) if(!rst) begin
    if(!idle) cycles<=cycles+1;
    if(io_valid) begin
      if(io_slot>=16 || logical_row>255) $fatal(1,"unexpected VC I/O address");
      if(io_write) begin
        if (^out===1'bx) $fatal(1,"unknown bits on write");
        $fdisplay(fd,"%0d %0d %0128h",io_slot,logical_row,out);
        writes<=writes+1;
      end else begin
        if (^memory[line]===1'bx) $fatal(1,"unknown bits in stage input");
        reads<=reads+1;
      end
    end
  end
  initial begin
    if (!$value$plusargs("fixture=%s",folder) || !$value$plusargs("trace=%s",trace) ||
        !$value$plusargs("words=%d",code_len) || !$value$plusargs("rows=%d",count_arg) ||
        !$value$plusargs("stores=%d",expected) || count_arg<1 || count_arg>255 ||
        code_len<1 || code_len>512 || expected<1) $fatal(1,"bad fixture");
    if ($value$plusargs("outer_shift=%d",outer_shift) && (outer_shift<0 || outer_shift>8))
      $fatal(1,"invalid outer shift");
    fd=$fopen(trace,"w");
    if(!fd) $fatal(1,"cannot open trace");
    count=8'(count_arg);
    $readmemh({folder,"/code.hex"},code,0,code_len-1);
    $readmemh({folder,"/input.hex"},memory);
    repeat(3) @(negedge clk);
    rst=0;
    for(int i=0;i<code_len;i++) begin
      @(negedge clk); cfg_we=1; cfg_addr=9'(i); cfg_data=code[i];
    end
    @(negedge clk); cfg_we=0; start=1;
    @(negedge clk); start=0;
    wait(done);
    if(fault || writes!=expected) $fatal(1,"VC stage fault or incomplete");
    $fclose(fd);
    $display("C31_VC_TRACE_PASS writes=%0d reads=%0d cycles=%0d",writes,reads,cycles);
    $finish;
  end
  initial begin #4000000; $fatal(1,"VC stage timeout"); end
endmodule
