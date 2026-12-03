`timescale 1ns/1ps
module tb_ladder;
  localparam [47:0] DDR=48'h000800000000;
  localparam integer ROWS=4096, RTT=80;
  reg clk=0; always #2.5 clk=~clk;
  reg rst=1,start=0,serial=0,done=0;
  wire irq,active,fault,watchdog;
  wire [31:0] epoch,debug;
  wire av,awv,wv,rr,br,rx_ready,rx_error,cfg_ready;
  wire [47:0] aa,awa;
  wire [4:0] id;
  wire [511:0] wd;
  wire [63:0] mask;
  reg rv=0,bv=0,put=0,cfg=0;
  reg [4:0] rid=0;
  reg [511:0] rd=0,put_data=0;
  reg [25:0] put_addr=0;
  reg [8:0] vc_addr=0;
  reg [31:0] vc_data=0;
  valence_s28_gen2_tile_top dut (
    .clk(clk),.rst(rst),.host_start(start),.host_serialize(serial),.tile_id(4'd2),
    .timeout_cycles(16'd0),.host_irq(irq),.active(active),.fault(fault),.timeout_irq(watchdog),
    .debug_word(6'd0),.debug_data(debug),.epoch(epoch),
    .mpu_base({336'd0,DDR}),.mpu_limit({336'd0,DDR+48'(ROWS*64-1)}),.mpu_enable(8'd1),
    .ring_mask(0),.page_stride(0),.buffer_select(1'b0),.expert_req(),.expert_ack(3'd0),
    .expert_error(3'd0),.expert_index(),.expert_offset(96'd0),
    .arvalid(av),.arready(1'b1),.araddr(aa),.arid(id),.rvalid(rv),.rready(rr),.rid(rid),.rdata(rd),.rresp(2'd0),
    .awvalid(awv),.awready(1'b1),.awaddr(awa),.wvalid(wv),.wready(1'b1),.wdata(wd),.wstrb(mask),
    .bvalid(bv),.bready(br),.bresp(2'd0),
    .rx_valid(put),.rx_ready(rx_ready),.rx_error(rx_error),.rx_addr(put_addr),.rx_epoch(epoch),
    .rx_data(put_data),.rx_mask(64'hffffffffffffffff),.rx_signal(1'b0),.rx_mailbox(3'd0),.rx_delta(32'd0),
    .arrive(1'b0),.barrier_valid(),.barrier_ready(1'b1),.barrier_epoch(),
    .release_valid(1'b0),.release_epoch(32'd0),.released(),
    .vc_cfg_we(cfg),.vc_cfg_addr(vc_addr),.vc_cfg_data(vc_data),.vc_cfg_ready(cfg_ready),
    .sc_prog_we(1'b0),.sc_prog_waddr(9'd0),.sc_prog_wdata(32'd0),
    .sc_cycles(),.sc_fetches(),.sc_writes(),.sc_warps(),
    .net_issue(),.net_ready(1'b0),.net_descriptor(),.net_ticket(),
    .net_complete(1'b0),.net_complete_ticket(32'd0),.net_complete_epoch(32'd0));
  reg [511:0] ddr[0:ROWS-1], ddr_final[0:ROWS-1], sram_final[0:32767];
  reg [511:0] firmware[0:255];
  reg [31:0] ucode[0:511];
  integer due[0:31], read_row[0:31];
  integer cycle=0, launch, start_r=-1, end_r=-1, start_w=-1, end_b=-1;
  integer aw=-1, b_due=-1, r_count=0, b_count=0, rr_target, b_target;
  integer pick, mmio_reads=0, mmio_writes=0, fd, n_fw, n_ucode, rc;
  integer guard=0;
  reg [511:0] w_hold;
  reg [63:0] w_mask;
  reg data_valid=0;
  string path;

  always @(posedge clk) begin
    cycle<=cycle+1;
    if(!rst) begin
      if(fault || watchdog) $fatal(1,"controller fault at cycle %0d",cycle);
      if(dut.front.ctrl.dv && dut.front.ctrl.ready && dut.front.ctrl.mmio && active) begin
        if(dut.front.ctrl.dw) mmio_writes<=mmio_writes+1;
        else mmio_reads<=mmio_reads+1;
      end
      if(av) begin
        if(aa<DDR || aa>=DDR+ROWS*64 || aa[5:0]!=0 || due[id]>=0) $fatal(1,"invalid AR");
        if(start_r<0) start_r<=cycle;
        due[id]<=cycle+RTT;
        read_row[id]<=int'((aa-DDR)>>6);
      end
      if(rv && rr) begin
        rv<=0; due[rid]<=-1; r_count<=r_count+1; end_r<=cycle;
      end else if(!rv) begin
        pick=-1;
        for(integer i=0;i<32;i=i+1)
          if(due[i]>=0 && cycle>=due[i]) pick=i;
        if(pick>=0) begin rv<=1; rid<=5'(pick); rd<=ddr[read_row[pick]]; end
      end
      if(awv) begin
        if(awa<DDR || awa>=DDR+ROWS*64 || awa[5:0]!=0 || aw>=0) $fatal(1,"invalid AW");
        if(start_w<0) start_w<=cycle;
        aw<=int'((awa-DDR)>>6);
      end
      if(wv) begin
        if(data_valid) $fatal(1,"overwritten write data");
        w_hold<=wd; w_mask<=mask; data_valid<=1;
      end
      if(aw>=0 && data_valid) begin
        for(integer lane=0;lane<64;lane=lane+1)
          if(w_mask[lane]) ddr[aw][lane*8 +: 8]<=w_hold[lane*8 +: 8];
        b_due<=cycle+RTT; aw<=-1; data_valid<=0;
      end
      if(b_due>=0 && cycle>=b_due) begin bv<=1; b_due<=-1; end
      if(bv && br) begin bv<=0; b_count<=b_count+1; end_b<=cycle; end
      if(b_due>=0) begin
        guard<=guard+1;
        if(irq) $fatal(1,"early IRQ before a pending AXI B");
      end
    end
  end

  task put_line(input [21:0] addr,input [511:0] data);
    begin
      @(negedge clk);
      put_addr={4'd2,addr}; put_data=data; put=1;
      #1;
      while(!rx_ready) begin @(negedge clk); #1; end
      if(rx_error) $fatal(1,"TCM PUT rejected");
      @(negedge clk); put=0;
    end
  endtask

  for(genvar bank=0;bank<64;bank=bank+1) begin : check_sram
    initial begin
      wait(done);
      for(integer row=0;row<8192;row=row+1)
        if(dut.storage.banks[bank].memory[row]!==sram_final[(bank/16)*8192+row][(bank%16)*32+:32])
          $fatal(1,"SRAM compare bank=%0d row=%0d found=%h want=%h",bank,row,
                 dut.storage.banks[bank].memory[row],sram_final[(bank/16)*8192+row][(bank%16)*32+:32]);
    end
  end

  initial begin
    if(!$value$plusargs("case=%s",path)) $fatal(1,"missing case");
    serial=$test$plusargs("serial");
    fd=$fopen({path,"/dims.txt"},"r");
    rc=$fscanf(fd,"%d %d %d %d",n_fw,n_ucode,rr_target,b_target);
    if(rc!=4 || n_fw<1 || n_fw>256 || n_ucode<1 || n_ucode>512) $fatal(1,"fixture geometry");
    $fclose(fd);
    for(integer i=0;i<ROWS;i=i+1) begin ddr[i]=0; ddr_final[i]=0; end
    for(integer i=0;i<32;i=i+1) due[i]=-1;
    $readmemh({path,"/ddr_init.hex"},ddr);
    $readmemh({path,"/ddr_final.hex"},ddr_final);
    $readmemh({path,"/sram_final.hex"},sram_final);
    $readmemh({path,"/npc.hex"},firmware,0,n_fw-1);
    $readmemh({path,"/vc.hex"},ucode,0,n_ucode-1);
    repeat(4) @(negedge clk);
    rst=0;
    repeat(3) @(negedge clk);
    if(debug!==32'h56313241) $fatal(1,"bad frozen TLV magic");
    for(integer i=0;i<n_fw;i=i+1) put_line(22'(64*i),firmware[i]);
    for(integer i=0;i<n_ucode;i=i+1) begin
      while(!cfg_ready) @(negedge clk);
      cfg=1; vc_addr=9'(i); vc_data=ucode[i];
      @(negedge clk);
    end
    cfg=0;
    repeat(16) @(negedge clk);
    launch=cycle; start=1;
    @(negedge clk); start=0;
    wait(irq); @(negedge clk);
    if(r_count!=rr_target || b_count!=b_target || !mmio_reads || !mmio_writes ||
       (b_count>0 && (end_b>=cycle || guard<RTT))) $fatal(1,"incomplete AXI/MMIO/IRQ");
    for(integer i=0;i<ROWS;i=i+1)
      if(ddr[i]!==ddr_final[i]) $fatal(1,"DDR row %0d compare",i);
    done=1;
    #1;
    $display("C28_LADDER_PASS serial=%0d wall=%0d ar=%0d b=%0d read_cycles=%0d write_cycles=%0d last_b_gap=%0d mmio_reads=%0d mmio_writes=%0d sram_bytes=2097152 ddr_bytes=%0d",
              serial,cycle-launch,r_count,b_count,r_count?end_r-start_r+1:0,b_count?end_b-start_w+1:0,b_count?cycle-end_b:0,mmio_reads,mmio_writes,ROWS*64);
    $finish;
  end
  initial begin #4000000; $fatal(1,"ladder simulation timeout"); end
endmodule
