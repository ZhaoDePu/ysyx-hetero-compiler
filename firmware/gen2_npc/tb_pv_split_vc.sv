module tb_pv_split_vc;
  reg clk=0;
  always #5 clk=~clk;
  reg rst=1,we=0,start=0;
  wire idle,done,fault,valid,write;
  wire [7:0] slot;
  wire [13:0] idx;
  reg [8:0] addr=0;
  reg [31:0] data=0,rom[0:18];
  reg [511:0] in_data;
  wire [511:0] out_data;
  reg [511:0] gain[0:7],want_hi[0:7],want_lo[0:7];
  reg [31:0] unit[0:0];
  string dir;
  integer seen=0, cycle=0, start_cycle, first_cycle, last_cycle;
  always @(posedge clk) cycle<=cycle+1;
  a12_vc_wave2 dut(
    .clk(clk),.rst(rst),.cfg_we(we),.cfg_addr(addr),.cfg_data(data),
    .start(start),.entry(9'd0),.work_count(8'd8),.active_lanes(16'hffff),.work_bank(1'b0),
    .idle(idle),.done(done),.fault(fault),.io_valid(valid),.io_ready(1'b1),
    .io_write(write),.io_slot(slot),.io_index(idx),.io_read_data(in_data),.io_write_data(out_data),
    .row_we(1'b0),.row_wr_addr(4'd0),.row_wr_data(512'd0),.row_rd_addr(4'd0),
    .fast_valid(1'b0),.fast_ready(),.fast_op(4'd0),.fast_fn(3'd0),.fast_bf16(2'd0),
    .fast_active(16'd0),.fast_a(512'd0),.fast_b(512'd0),.fast_out_valid(),.fast_out_ready(1'b1),
    .fast_y(),.fast_scalar(),.fast_squares(),.q16_sum(),.topk_clear(1'b0),.topk_take(1'b0),
    .topk_ready(),.topk_value(32'd0),.topk_index(16'd0),.topk_limit(7'd0),
    .topk_rd(6'd0),.topk_rd_value(),.topk_rd_index(),.topk_count());
  always @* begin
    in_data=0;
    case (slot)
      0: in_data=gain[idx[8:6]];
      3: in_data[31:0]=unit[0];
      4: in_data[31:0]=32'hb4bfff80;
      default: in_data=0;
    endcase
  end
  always @(posedge clk) if(!rst && valid && write) begin
    if(slot!==1 && slot!==2) $fatal(1,"wrong write slot %0d",slot);
    for(integer i=0;i<16;i=i+1) begin
      if(slot==1 && out_data[32*i+:32]!==want_hi[idx[8:6]][32*i+:32])
        $fatal(1,"high word[%0d,%0d] got=%h want=%h",idx[8:6],i,
               out_data[32*i+:32],want_hi[idx[8:6]][32*i+:32]);
      if(slot==2 && out_data[32*i+:8]!==want_lo[idx[8:6]][32*i+:8])
        $fatal(1,"low byte[%0d,%0d] got=%h want=%h",idx[8:6],i,
               out_data[32*i+:8],want_lo[idx[8:6]][32*i+:8]);
    end
    if(seen==0) first_cycle<=cycle;
    last_cycle<=cycle;
    seen<=seen+1;
  end
  initial begin
    if(!$value$plusargs("vectors=%s",dir)) $fatal(1,"no microcode");
    $readmemh({dir,"/microcode.hex"},rom);
    $readmemh({dir,"/gains.hex"},gain);
    $readmemh({dir,"/high.hex"},want_hi);
    $readmemh({dir,"/low.hex"},want_lo);
    $readmemh({dir,"/inverse.hex"},unit);
    repeat(3) @(negedge clk);
    rst=0;
    for(integer i=0;i<19;i=i+1) begin
      @(negedge clk); we=1; addr=9'(i); data=rom[i];
    end
    @(negedge clk); we=0; start=1; start_cycle=cycle;
    @(negedge clk); start=0;
    wait(done);
    if(fault || seen!=16) $fatal(1,"bad completion");
    $display("C25B_PV_VC_PASS lanes=128 first=%0d last=%0d done=%0d",
             first_cycle-start_cycle,last_cycle-start_cycle,cycle-start_cycle);
    $finish;
  end
  initial begin #30000; $fatal(1,"timeout"); end
endmodule
