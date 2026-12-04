// Directed tie and sign tests using the shipped macro on the signed P3-M4 VC.
module top1_tb;
  reg clk=0;
  always #5 clk=~clk;
  reg rst=1,cfg_we=0,start=0;
  reg [9:0] cfg_addr;
  reg [31:0] cfg_data,rom[0:1023];
  wire idle,done,fault,io_valid,io_write;
  wire [7:0] io_slot;
  wire [13:0] io_index;
  wire [511:0] io_write_data;
  reg [511:0] io_read_data;
  reg [31:0] score[0:511];
  reg [31:0] base,expected_id,expected_score;
  reg dn_mode=0;
  reg [31:0] dn_in[0:16769],dn_gold[0:16511];
  wire [6:0] dn_row=io_index[12:6];
  wire [2:0] dn_chunk=io_index[2:0];
  integer dn_writes=0;
  reg [63:0] result;
  string romfile;

  a12_vc_wave2 dut(.clk(clk),.rst(rst),.cancel(1'b0),.cfg_we(cfg_we),
    .cfg_addr(cfg_addr),.cfg_data(cfg_data),.start(start),.start_page(!dn_mode),
    .entry(dn_mode ? 9'd256 : 9'd260),.work_count(dn_mode ? 8'd128 : 8'd1),.active_lanes(16'hffff),.work_bank(1'b0),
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
    for(integer lane=0;lane<16;lane=lane+1) begin
      if(dn_mode) begin
        case(io_slot)
          2: io_read_data[32*lane+:32]=dn_in[16640+16*dn_row[6:4]+lane];
          3: io_read_data[32*lane+:32]=dn_in[16512+16*dn_chunk+lane];
          4: io_read_data[32*lane+:32]=dn_in[16384+16*dn_chunk+lane];
          7: io_read_data[32*lane+:32]=dn_in[128*dn_row+16*dn_chunk+lane];
          0: if(lane==0) io_read_data[31:0]=dn_in[16768];
          1: if(lane==0) io_read_data[31:0]=dn_in[16769];
          8: if(lane==0) io_read_data[31:0]=32'd1<<dn_row[3:0];
          default: ;
        endcase
      end else begin
        if(io_slot==0) io_read_data[32*lane+:32]=score[16*io_index[4:0]+lane];
        if(io_slot==1) io_read_data[32*lane+:32]=32'h100000-base-{23'd0,io_index[4:0],4'd0}-32'(lane);
        if(io_slot==5 && lane==0) io_read_data[31:0]=32'hffffffff;
        if(io_slot==6 && lane!=0) io_read_data[32*lane+:32]=1;
        if(io_slot==7 && lane!=1) io_read_data[32*lane+:32]=1;
      end
    end
  end
  always @(posedge clk)
    if(io_valid && io_write) begin
      if(!dn_mode && io_slot==2)
        result<=io_write_data[63:0];
      if(dn_mode && io_slot==6) begin
        for(integer lane=0;lane<16;lane=lane+1)
          if(io_write_data[32*lane+:32]!==dn_gold[128*dn_row+16*dn_chunk+lane])
            $fatal(1,"DN state row=%0d chunk=%0d lane=%0d",dn_row,dn_chunk,lane);
        dn_writes<=dn_writes+1;
      end
      if(dn_mode && io_slot==5) begin
        if(io_write_data[31:0]!==dn_gold[16384+dn_row])
          $fatal(1,"DN score row=%0d got=%h gold=%h",dn_row,io_write_data[31:0],dn_gold[16384+dn_row]);
        dn_writes<=dn_writes+1;
      end
    end

  task automatic run_case;
    integer cycles;
    @(negedge clk); start=1;
    @(negedge clk); start=0;
    cycles=0;
    while(!done && !fault && cycles<400000) begin
      @(negedge clk);
      cycles=cycles+1;
    end
    if (fault || !done) $fatal(1,"unexpected VC fault or timeout");
    if (!dn_mode && result!=={expected_id,expected_score})
      $fatal(1,"got %h expected %h",result,{expected_id,expected_score});
  endtask

  initial begin
    if (!$value$plusargs("rom=%s",romfile)) $fatal(1,"missing ROM path");
    $readmemh(romfile,rom);
    repeat(4) @(negedge clk);
    rst=0;
    for(integer i=0;i<1024;i=i+1) begin
      cfg_we=1; cfg_addr=10'(i); cfg_data=rom[i];
      @(negedge clk);
    end
    cfg_we=0;
    base=32'd65536;
    for(integer i=0;i<512;i=i+1) score[i]=32'hc0000000;
    score[9]=32'h3f800000; score[301]=32'h3f800000;
    expected_id=base+9; expected_score=32'h3f800000;
    run_case();
    for(integer i=0;i<512;i=i+1) score[i]=0;
    expected_id=base; expected_score=0;
    run_case();
    base=32'd196608;
    for(integer i=0;i<512;i=i+1) score[i]=32'hc0000000;
    score[511]=32'hbf800000;
    expected_id=base+511; expected_score=32'hbf800000;
    run_case();
    $display("PASS signed P3-M4 Top-1 3/3, global-offset tie, all-zero tie and final negative maximum");
    $readmemh({romfile,".dn-in"},dn_in);
    $readmemh({romfile,".dn-gold"},dn_gold);
    dn_mode=1;
    run_case();
    if(dn_writes!=1152) $fatal(1,"incomplete DN output");
    $display("PASS signed P3-M4 nonzero DeltaNet state + output 66,048 B exact against Wave2-C99");
    $finish;
  end
endmodule
