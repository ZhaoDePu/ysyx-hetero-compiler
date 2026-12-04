
// Test-only harness drives the untouched frozen VC sequencer.
module c31_q16_tb;
  reg clk=0;
  always #5 clk=~clk;
  reg rst=1, cfg_we=0, start=0;
  reg [8:0] cfg_addr=0;
  reg [31:0] cfg_data=0;
  reg [7:0] count=0;
  wire idle, done, fault, io_valid, io_write;
  wire [7:0] io_slot;
  wire [13:0] io_index;
  wire [511:0] io_wdata;
  reg [31:0] code[0:511];
  reg [511:0] words[0:254], expected[0:254];
  int writes=0, reads=0, cycles=0, count_arg, code_len;
  string folder;
  a12_vc_wave2 dut(
    .clk(clk),.rst(rst),.cfg_we(cfg_we),.cfg_addr(cfg_addr),.cfg_data(cfg_data),
    .start(start),.entry(9'd0),.work_count(count),.active_lanes(16'hffff),.work_bank(1'b0),
    .idle(idle),.done(done),.fault(fault),.io_valid(io_valid),.io_ready(1'b1),.io_write(io_write),
    .io_slot(io_slot),.io_index(io_index),.io_read_data(words[io_index[13:6]]),.io_write_data(io_wdata),
    .row_we(1'b0),.row_wr_addr(4'd0),.row_wr_data(512'd0),.row_rd_addr(4'd0),
    .fast_valid(1'b0),.fast_ready(),.fast_op(4'd0),.fast_fn(3'd0),.fast_bf16(2'd0),
    .fast_active(16'd0),.fast_a(512'd0),.fast_b(512'd0),.fast_out_valid(),.fast_out_ready(1'b1),
    .fast_y(),.fast_scalar(),.fast_squares(),.q16_sum(),.topk_clear(1'b0),.topk_take(1'b0),
    .topk_ready(),.topk_value(32'd0),.topk_index(16'd0),.topk_limit(7'd0),.topk_rd(6'd0),
    .topk_rd_value(),.topk_rd_index(),.topk_count());
  always @(posedge clk) if (!rst) begin
    if (!idle) cycles <= cycles+1;
    if (io_valid) begin
      if (io_slot!=0 || io_index[5:0] != 0) $fatal(1,"invalid converter address");
      if (io_write) begin
        if (writes>=count_arg || io_index[13:6]!=writes) $fatal(1,"write order");
        for (int i=0; i<16; i++)
          if (io_wdata[i*32+:32]!==expected[writes][i*32+:32])
            $fatal(1,"row=%0d lane=%0d input=%h expected=%h actual=%h",
                   writes,i,words[writes][i*32+:32],expected[writes][i*32+:32],io_wdata[i*32+:32]);
        writes<=writes+1;
      end else begin
        if (reads>=count_arg || io_index[13:6]!=reads) $fatal(1,"read order");
        reads<=reads+1;
      end
    end
  end
  initial begin
    if (!$value$plusargs("fixture=%s",folder) || !$value$plusargs("words=%d",code_len) ||
        !$value$plusargs("rows=%d",count_arg) || count_arg<1 || count_arg>255 ||
        code_len<1 || code_len>512) $fatal(1,"bad fixture");
    count=8'(count_arg);
    $readmemh({folder,"/code.hex"},code,0,code_len-1);
    $readmemh({folder,"/input.hex"},words,0,count_arg-1);
    $readmemh({folder,"/expected.hex"},expected,0,count_arg-1);
    repeat(3) @(negedge clk);
    rst=0;
    for(int i=0;i<code_len;i++) begin
      @(negedge clk); cfg_we=1; cfg_addr=9'(i); cfg_data=code[i];
    end
    @(negedge clk); cfg_we=0; start=1;
    @(negedge clk); start=0;
    wait(done);
    if(fault || writes!=count_arg || reads!=count_arg) $fatal(1,"VC job fault or incomplete");
    $display("C31_Q16_PASS vectors=%0d lanes=%0d bytes=%0d code_bytes=%0d cycles=%0d",
             writes,writes*16,writes*64,code_len*4,cycles);
    $finish;
  end
  initial begin #12500000; $fatal(1,"conversion timeout"); end
endmodule
