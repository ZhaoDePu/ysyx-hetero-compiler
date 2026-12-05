// Real first-layer RMS input, gamma, and Wave2-C99 oracle.
module rms_probe;
  reg clk=0;
  always #5 clk=~clk;
  reg rst=1,cfg_we=0,start=0;
  reg [9:0] cfg_addr;
  reg [31:0] cfg_data,rom[0:18];
  reg [31:0] facts[0:3071];
  wire idle,done,fault,io_valid,io_write;
  wire [7:0] io_slot;
  wire [13:0] io_index;
  wire [511:0] io_write_data;
  reg [511:0] io_read_data;
  integer count=0,diff=0,cycles=0;
  a12_vc_wave2 dut(.clk(clk),.rst(rst),.cancel(1'b0),.cfg_we(cfg_we),
    .cfg_addr(cfg_addr),.cfg_data(cfg_data),.start(start),.start_page(1'b0),
    .entry(9'd0),.work_count(8'd64),.active_lanes(16'hffff),.work_bank(1'b0),
    .idle(idle),.done(done),.fault(fault),.io_valid(io_valid),.io_ready(1'b1),
    .io_write(io_write),.io_slot(io_slot),.io_index(io_index),.io_read_data(io_read_data),
    .io_write_data(io_write_data),.row_we(1'b0),.row_wr_addr(4'd0),
    .row_wr_data(512'd0),.row_rd_addr(4'd0),.fast_valid(1'b0),.fast_ready(),
    .fast_op(4'd0),.fast_fn(3'd0),.fast_bf16(2'd0),.fast_active(16'd0),
    .fast_a(512'd0),.fast_b(512'd0),.fast_out_valid(),.fast_out_ready(1'b0),
    .fast_y(),.fast_scalar(),.fast_squares(),.q16_sum(),.topk_clear(1'b0),
    .topk_take(1'b0),.topk_ready(),.topk_value(32'd0),.topk_index(16'd0),
    .topk_limit(7'd0),.topk_rd(6'd0),.topk_rd_value(),.topk_rd_index(),.topk_count());

  always @* begin
    io_read_data=0;
    for(integer i=0;i<16;i=i+1) begin
      if(io_slot==0) io_read_data[32*i+:32]=facts[{io_index[11:6],4'd0}+i];
      if(io_slot==1) io_read_data[32*i+:32]=facts[1024+{io_index[11:6],4'd0}+i];
    end
    if(io_slot==3) io_read_data[31:0]=32'h358637bd;
    if(io_slot==4) io_read_data[31:0]=32'h3a800000;
  end

  always @(posedge clk) if(!rst) begin
    cycles=cycles+1;
    if(dut.state==4 && dut.exe_out_valid &&
       (dut.pc<=5 || dut.pc>=6 && dut.pc<=10)) begin
      $display("pc=%0d group=%0d a=%08h b=%08h scalar=%08h lane0=%08h",
        dut.pc,{io_index[11:6]}, dut.exe_a[31:0],dut.exe_b[31:0],dut.exe_scalar,dut.exe_y[31:0]);
    end
    if(io_valid && io_write) begin
      for(integer i=0;i<16;i=i+1) begin
        if(io_write_data[32*i+:32]!==facts[2048+{io_index[11:6],4'd0}+i]) begin
          if(diff==0) $display("first_mismatch=%0d expected=%08h actual=%08h",
            {io_index[11:6],4'd0}+i,facts[2048+{io_index[11:6],4'd0}+i],io_write_data[32*i+:32]);
          diff=diff+1;
        end
        count=count+1;
      end
    end
  end

  initial begin
    string source;
    if(!$value$plusargs("vectors=%s",source)) $fatal(1,"missing one-vector input");
    $readmemh(source,facts);
    if(!$value$plusargs("rom=%s",source)) $fatal(1,"missing ROM");
    $readmemh(source,rom);
    repeat(4) @(negedge clk);
    rst=0;
    for(integer i=0;i<19;i=i+1) begin
      cfg_we=1;cfg_addr=10'(i);cfg_data=rom[i];
      @(negedge clk);
    end
    cfg_we=0;start=1;
    @(negedge clk);start=0;
    while(!done && !fault && cycles<20000) @(negedge clk);
    $display("rms_words=%0d mismatches=%0d fault=%0d done=%0d",count,diff,fault,done);
    if(count!=1024 || fault || !done || diff!=0) $fatal(1,"RMS probe mismatch");
    $finish;
  end
endmodule
