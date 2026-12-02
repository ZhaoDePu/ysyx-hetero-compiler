module tb_pv_correct_vc;
  reg clk=0;
  always #5 clk=~clk;
  reg rst=1,we=0,start=0;
  wire done,fault,valid,write;
  wire [7:0] slot;
  wire [13:0] idx;
  reg [8:0] addr=0;
  reg [31:0] data=0,rom[0:7];
  reg [511:0] in_data,raw[0:7],sum[0:7],expected[0:7];
  wire [511:0] out_data;
  integer seen=0, cycle=0, start_cycle;
  string dir;
  always @(posedge clk) cycle<=cycle+1;
  a12_vc_wave2 dut(
    .clk(clk),.rst(rst),.cfg_we(we),.cfg_addr(addr),.cfg_data(data),
    .start(start),.entry(9'd0),.work_count(8'd8),.active_lanes(16'hffff),.work_bank(1'b0),
    .idle(),.done(done),.fault(fault),.io_valid(valid),.io_ready(1'b1),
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
      0: in_data=raw[idx[8:6]];
      1: in_data=sum[idx[8:6]];
      3: in_data[31:0]=32896;
      default: in_data=0;
    endcase
  end
  always @(posedge clk) if(!rst && valid && write) begin
    if(slot!==2 || out_data!==expected[idx[8:6]]) $fatal(1,"wrong corrected result block=%0d",idx[8:6]);
    seen<=seen+1;
  end
  initial begin
    if(!$value$plusargs("vectors=%s",dir)) $fatal(1,"no correction vectors");
    $readmemh({dir,"/microcode.hex"},rom);
    $readmemh({dir,"/raw.hex"},raw);
    $readmemh({dir,"/sum.hex"},sum);
    $readmemh({dir,"/expected.hex"},expected);
    repeat(3) @(negedge clk);
    rst=0;
    for(integer i=0;i<8;i=i+1) begin
      @(negedge clk); we=1; addr=9'(i); data=rom[i];
    end
    @(negedge clk); we=0; start=1; start_cycle=cycle;
    @(negedge clk); start=0;
    wait(done);
    if(fault || seen!=8) $fatal(1,"bad correction completion");
    $display("C25B_PV_VC_CORRECT_PASS lanes=128 cycles=%0d",cycle-start_cycle);
    $finish;
  end
  initial begin #30000; $fatal(1,"timeout"); end
endmodule
