
`timescale 1ns/1ps
// Four-state A13 witness for the C32 online G64 path. Testbench only.
module c32_g64_tile_tb;
  localparam [47:0] DDR=48'h0800000000, OUTPUT=DDR+48'h01000000;
  localparam int RTT=80, INPUT_ROWS=262144, OUT_ROWS=1024;
  reg clk=0; always #2.5 clk=~clk;
  reg rst=1,start=0,put=0,cfg=0;
  reg [25:0] put_addr=0;
  reg [511:0] put_data=0;
  reg [8:0] vc_addr=0;
  reg [31:0] vc_data=0;
  wire irq,active,fault,watchdog,rx_ready,rx_error,cfg_ready;
  wire av,rr,awv,wv,br,last,tc,vc,tma,push;
  wire [47:0] araddr,awaddr;
  wire [7:0] arlen,awlen;
  wire [4:0] arid;
  wire [2:0] queue;
  wire [511:0] wdata;
  wire [63:0] wstrb;
  reg [511:0] input_mem[0:INPUT_ROWS-1],output_mem[0:OUT_ROWS-1],expect_mem[0:OUT_ROWS-1];
  reg [511:0] firmware[0:255];
  reg [31:0] ucode[0:511];
  integer r_ptr=0,r_left=0,r_due=0,r_count=0,ar_count=0;
  integer w_ptr=0,w_left=0,b_due=0,w_count=0,b_count=0,aw_count=0;
  integer n_in,n_out,n_read,n_tc,n_ld0,n_ld1,n_vc,n_st,sc_words;
  reg sc_we=0;
  reg [8:0] sc_addr=0;
  reg [31:0] sc_data=0,sc_code[0:511];
  wire [31:0] sc_cycles;
  integer cycle=0,start_at,last_b=-1,vc_cycles=0,tma_cycles=0,overlap=0;
  int q_count[0:6];
  int fw_rows,vc_words,n_sc;
  reg [4:0] r_id=0;
  reg b_valid=0,r_from_output=0;
  wire arready=r_left==0;
  wire awready=w_left==0 && b_due==0 && !b_valid;
  wire wready=w_left>0;
  wire rvalid=r_left>0 && cycle>=r_due;
  string path;

  projection_tb tile(
    .clk(clk),.rst(rst),.host_start(start),.host_serialize(1'b1),
    .irq(irq),.active(active),.fault(fault),.timeout_irq(watchdog),.epoch(),
    .sc_prog_we(sc_we),.sc_prog_addr(sc_addr),.sc_prog_data(sc_data),.sc_bench_enable(1'b1),.bench_sc_cycles(sc_cycles),
    .fw_tcm_we(1'b0),.fw_tcm_addr(12'd0),.fw_tcm_data(32'd0),
    .vc_cfg_we(cfg),.vc_cfg_addr(vc_addr),.vc_cfg_data(vc_data),.vc_cfg_ready(cfg_ready),
    .rx_valid(put),.rx_addr(put_addr),.rx_data(put_data),.rx_ready(rx_ready),.rx_error(rx_error),
    .arvalid(av),.arready(arready),.araddr(araddr),.arlen(arlen),.arid(arid),
    .rvalid(rvalid),.rready(rr),.rid(r_id),.rdata(r_from_output ? output_mem[r_ptr] : input_mem[r_ptr]),.rlast(r_left==1),
    .awvalid(awv),.awready(awready),.awaddr(awaddr),.awlen(awlen),.wvalid(wv),.wready(wready),
    .wdata(wdata),.wstrb(wstrb),.wlast(last),.bvalid(b_valid),.bresp(2'b0),.bready(br),
    .bench_push(push),.bench_queue(queue),.bench_tc_busy(tc),.bench_tc_panel(),.bench_tc_done(),
    .bench_tc_result(),.bench_result_word(),.bench_result_epoch(),.bench_mailbox_ack(),.bench_ack_word(),
    .bench_vc_busy(vc),.bench_tma_busy(tma),.bench_debug());
  always @(posedge clk) begin
    cycle<=cycle+1;
    if(!rst) begin
      if(fault || watchdog) $fatal(1,"Tile control error at %0d",cycle);
      if(irq && (b_due!=0 || b_valid)) $fatal(1,"IRQ before final B");
      if(active) begin
        vc_cycles<=vc_cycles+int'(vc);
        tma_cycles<=tma_cycles+int'(tma);
        overlap<=overlap+int'(vc && tma);
      end
      if(push) begin
        if(queue>=7) $fatal(1,"invalid queue");
        q_count[queue]<=q_count[queue]+1;
      end
      if(av && arready) begin
        if(araddr[5:0]!=0 || int'(araddr[11:0])+64*(1+int'(arlen))>4096 ||
           !((araddr>=DDR && araddr+64*(1+int'(arlen))<=DDR+64*n_in) ||
             (araddr>=OUTPUT && araddr+64*(1+int'(arlen))<=OUTPUT+64*n_out)))
          $fatal(1,"illegal AXI AR");
        r_from_output<=araddr>=OUTPUT;
        r_ptr<=int'((araddr-(araddr>=OUTPUT ? OUTPUT : DDR))>>6);
        r_left<=1+int'(arlen); r_id<=arid;
        r_due<=cycle+RTT; ar_count<=ar_count+1;
      end
      if(rvalid && rr) begin
        r_ptr<=r_ptr+1; r_left<=r_left-1; r_count<=r_count+1;
      end
      if(awv && awready) begin
        if(awaddr<OUTPUT || awaddr+64*(1+int'(awlen))>OUTPUT+64*n_out ||
           awaddr[5:0]!=0 || int'(awaddr[11:0])+64*(1+int'(awlen))>4096)
          $fatal(1,"illegal AXI AW");
        w_ptr<=int'((awaddr-OUTPUT)>>6); w_left<=1+int'(awlen);
        aw_count<=aw_count+1;
      end
      if(wv && wready) begin
        if(last!=(w_left==1) || wstrb!==64'hffffffffffffffff) $fatal(1,"wrong W burst");
        output_mem[w_ptr]<=wdata; w_ptr<=w_ptr+1; w_left<=w_left-1; w_count<=w_count+1;
        if(w_left==1)b_due<=cycle+RTT;
      end
      if(b_due!=0 && cycle>=b_due) begin b_valid<=1; b_due<=0; end
      if(b_valid && br) begin b_valid<=0; b_count<=b_count+1; last_b<=cycle; end
    end
  end
  initial begin
    if (!$value$plusargs("case=%s",path) || !$value$plusargs("fw_rows=%d",fw_rows)
        || !$value$plusargs("vc_words=%d",vc_words) || fw_rows<1 || fw_rows>256 || vc_words<1 || vc_words>512)
      $fatal(1,"invalid DN fixture args");
    if (!$value$plusargs("n_sc=%d",n_sc)) n_sc=1;
    if (!$value$plusargs("sc_words=%d",sc_words) || sc_words<0 || sc_words>512 ||
        !$value$plusargs("n_in=%d",n_in) || n_in<1 || n_in>INPUT_ROWS ||
        !$value$plusargs("n_out=%d",n_out) || n_out<1 || n_out>OUT_ROWS ||
        !$value$plusargs("n_read=%d",n_read) || !$value$plusargs("n_tc=%d",n_tc) ||
        !$value$plusargs("n_ld0=%d",n_ld0) || !$value$plusargs("n_ld1=%d",n_ld1) ||
        !$value$plusargs("n_st=%d",n_st) || !$value$plusargs("n_vc=%d",n_vc))
      $fatal(1,"invalid G64 fixture args");
    for(int q=0;q<7;q++) q_count[q]=0;
    for(int l=0;l<OUT_ROWS;l++) output_mem[l]='0;
    $readmemh({path,"/input.hex"},input_mem,0,n_in-1);
    $readmemh({path,"/expected.hex"},expect_mem,0,n_out-1);
    $readmemh({path,"/npc.hex"},firmware,0,fw_rows-1);
    $readmemh({path,"/vc.hex"},ucode,0,vc_words-1);
    if(sc_words>0) $readmemh({path,"/sc.hex"},sc_code,0,sc_words-1);
    repeat(5) @(negedge clk);
    rst=0;
    for(int row=0;row<fw_rows;row++) begin
      @(negedge clk); put_addr=26'(row*64); put_data=firmware[row]; put=1;
      #1; while(!rx_ready) begin @(negedge clk); #1; end
      if(rx_error) $fatal(1,"NPC TCM put error");
      @(negedge clk); put=0;
    end
    for(int row=0;row<vc_words;row++) begin
      @(negedge clk); vc_addr=9'(row); vc_data=ucode[row]; cfg=1;
      #1; while(!cfg_ready) begin @(negedge clk); #1; end
    end
    @(negedge clk); cfg=0;
    for(int row=0;row<sc_words;row++) begin
      @(negedge clk); sc_addr=9'(row); sc_data=sc_code[row]; sc_we=1;
    end
    @(negedge clk); sc_we=0; start=1; start_at=cycle;
    @(negedge clk); start=0;
    wait(irq);
    @(negedge clk);
    if(active || fault || last_b<start_at || last_b>=cycle || b_count!=aw_count ||
       r_count!=n_read || w_count!=n_out || q_count[0]!=n_ld0 || q_count[1]!=n_ld1 ||
       q_count[2]!=n_st || q_count[3]!=n_tc || q_count[4]!=n_vc || q_count[5]!=n_sc || q_count[6]!=0)
      $fatal(1,"wrong retirement schedule");
    $writememh({path,"/observed.hex"},output_mem,0,n_out-1);
    for(int row=0;row<n_out;row++)
      if(output_mem[row]!==expect_mem[row]) $fatal(1,"wrong DDR output at row %0d",row);
    $display("C32_G64_TILE_PASS cycles=%0d last_b=%0d vc_busy=%0d tma_busy=%0d vc_tma_overlap=%0d ar=%0d aw=%0d b=%0d checked=%0d sc_cycles=%0d",
             cycle-start_at,last_b-start_at,vc_cycles,tma_cycles,overlap,ar_count,aw_count,b_count,n_out*64,sc_cycles);
    $finish;
  end
  initial begin #40000000; $fatal(1,"DN batch timeout"); end
endmodule
