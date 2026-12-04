`timescale 1ns/1ps
module tb_c30_mailbox_tile;
  localparam [21:0] BASE = 22'h080000, OUTPUT_BASE = 22'h084000;
  localparam integer FIRST = 1572864, SECOND_BANK = 1048576;
  reg clk=0;
  always #2.5 clk=~clk;
  reg rst=1, start=0, put=0;
  reg [25:0] put_addr=0;
  reg [511:0] put_data=0;
  wire irq,active,fault,timeout_irq,rx_ready,rx_error;
  wire [31:0] epoch;
  wire av,awv,wv,rr,br,wlast;
  wire [47:0] araddr,awaddr;
  wire [4:0] arid;
  wire [7:0] arlen,awlen;
  wire [511:0] wdata;
  wire [63:0] wstrb;
  localparam [47:0] DDR=48'h000800000000;
  reg board_mode=0;
  reg [511:0] ddr[0:511];
  integer r_row=0, r_left=0, r_count=0, w_row=0, w_left=0, w_count=0, b_timer=0, b_count=0;
  reg [4:0] r_id=0;
  reg b_valid=0;
  wire arready=board_mode && r_left==0;
  wire awready=board_mode && w_left==0 && b_timer==0 && !b_valid;
  wire wready=board_mode && w_left>0;
`ifdef C30_P2C
  reg fw_we=0;
  reg [11:0] fw_addr=0;
  reg [31:0] fw_data=0;
`define MAIL_PRESENT dut.front.ctrl.result_present
`else
`define MAIL_PRESENT dut.front.ctrl.result_full
`endif

  valence_s28_gen2_tile_top dut (
`ifdef C30_P2C
    .fw_tcm_we(fw_we),.fw_tcm_addr(fw_addr),.fw_tcm_data(fw_data),.fw_tcm_strb(4'hf),
`endif
    .clk(clk),.rst(rst),.host_start(start),.host_serialize(1'b0),.tile_id(4'd2),
    .timeout_cycles(16'd0),.host_irq(irq),.active(active),.fault(fault),.timeout_irq(timeout_irq),
    .debug_word(6'd0),.epoch(epoch),.mpu_base({336'd0,DDR}),
    .mpu_limit({336'd0,DDR+48'd32767}),.mpu_enable(8'd1),
    .ring_mask(32'd0),.page_stride(32'd0),.buffer_select(1'b0),
    .expert_ack(3'd0),.expert_error(3'd0),.expert_offset(96'd0),
    .arvalid(av),.arready(arready),.araddr(araddr),.arlen(arlen),.arid(arid),
    .rvalid(r_left>0),.rready(rr),.rlast(r_left==1),.rid(r_id),.rdata(ddr[r_row]),.rresp(2'd0),
    .awvalid(awv),.awready(awready),.awaddr(awaddr),.awlen(awlen),.wvalid(wv),.wready(wready),
    .wlast(wlast),.wdata(wdata),.wstrb(wstrb),.bvalid(b_valid),.bready(br),.bresp(2'd0),
    .rx_valid(put),.rx_ready(rx_ready),.rx_error(rx_error),.rx_addr(put_addr),.rx_epoch(epoch),
    .rx_data(put_data),.rx_mask(64'hffffffffffffffff),.rx_signal(1'b0),.rx_mailbox(3'd0),.rx_delta(32'd0),
    .arrive(1'b0),.barrier_ready(1'b0),.release_valid(1'b0),.release_epoch(32'd0),
    .vc_cfg_we(1'b0),.vc_cfg_addr(9'd0),.vc_cfg_data(32'd0),
    .sc_prog_we(1'b0),.sc_prog_waddr(9'd0),.sc_prog_wdata(32'd0),
    .net_ready(1'b0),.net_complete(1'b0),.net_complete_ticket(32'd0),.net_complete_epoch(32'd0));

  reg [511:0] fw_branch[0:255], fw_explicit[0:255], fw_board[0:255], sram1[0:256], sram2[0:256];
  always @(posedge clk) if(board_mode && !rst) begin
    if(av && arready) begin
      if(araddr<DDR || araddr+64*(1+int'(arlen))>DDR+32768 || araddr[5:0]!=0 ||
         int'(araddr[11:0])+64*(1+int'(arlen))>4096) $fatal(1,"invalid DMA AR");
      r_row<=int'((araddr-DDR)>>6); r_left<=1+int'(arlen); r_id<=arid;
    end
    if(r_left>0 && rr) begin
      r_row<=r_row+1; r_left<=r_left-1; r_count<=r_count+1;
    end
    if(awv && awready) begin
      if(awaddr<DDR || awaddr+64*(1+int'(awlen))>DDR+32768 || awaddr[5:0]!=0 ||
         int'(awaddr[11:0])+64*(1+int'(awlen))>4096) $fatal(1,"invalid DMA AW");
      w_row<=int'((awaddr-DDR)>>6); w_left<=1+int'(awlen);
    end
    if(wv && wready) begin
      if(wlast!==(w_left==1) || wstrb!==64'hffffffffffffffff) $fatal(1,"invalid DMA W");
      ddr[w_row]<=wdata; w_row<=w_row+1; w_left<=w_left-1; w_count<=w_count+1;
      if(w_left==1) b_timer<=64;
    end
    if(b_timer>0) begin
      if(irq) $fatal(1,"IRQ while final AXI B still pending");
      b_timer<=b_timer-1;
      if(b_timer==1) b_valid<=1;
    end
    if(b_valid && br) begin
      b_valid<=0;
      b_count<=b_count+1;
    end
  end
  integer scenario=0, activation=1, start_count=0, stale_drops=0;
  reg [31:0] prior_epoch;
  integer cycle=0, launch_cycle, producer_count=0, sram_writes=0, mailbox_reads=0;
  integer wrong_ack=0, accepted_ack=0, backpressure=0;
  reg pending_ack_epoch=0;
  reg [31:0] written_ack_epoch=0;
  reg [21:0] out_addr;

  always @(posedge clk) begin
    cycle<=cycle+1;
    if(!rst && (fault || timeout_irq || (!board_mode && (av || awv || wv))))
      $fatal(1,"unexpected fault, watchdog or DMA traffic cycle=%0d", cycle);
    if(active) begin
      if(dut.tc_req && dut.tc_ready && dut.tc_write) begin
        out_addr=OUTPUT_BASE + 22'((sram_writes/2)*128 + (sram_writes%2)*64);
        if(scenario==2 && sram_writes>=2) out_addr=out_addr+128;
        if(dut.tc_addr!==out_addr ||
           dut.tc_wdata!=={16{32'(activation*(sram_writes%2==0 ? FIRST : SECOND_BANK))}})
          $fatal(1,"unexpected TC SRAM write got addr=%h value=%h expected addr=%h write=%0d",
                 dut.tc_addr,dut.tc_wdata[31:0],out_addr,sram_writes);
        sram_writes<=sram_writes+1;
      end
      if(dut.result_valid && !dut.result_ready)
        backpressure<=backpressure+1;
      if(dut.result_valid && dut.result_ready) begin
        if(dut.result_epoch!=epoch) begin
          if(scenario!=2 || dut.result_epoch!=epoch-1 || `MAIL_PRESENT!==0)
            $fatal(1,"stale producer marked valid");
          stale_drops<=stale_drops+1;
        end else begin
          if(dut.result_data!==32'(activation*FIRST))
            $fatal(1,"unexpected live TC result %h", dut.result_data);
          producer_count<=producer_count+1;
        end
      end
      if(dut.front.ctrl.dv && dut.front.ctrl.ready && dut.front.ctrl.mmio) begin
        if(!dut.front.ctrl.dw) begin
          case(dut.front.ctrl.da[7:0])
            8'h8c: begin
              if(`MAIL_PRESENT!==1 || dut.front.ctrl.read_data!==32'(activation*FIRST))
                $fatal(1,"stale or bad mailbox DATA read");
              mailbox_reads<=mailbox_reads+1;
            end
            8'h90: if(`MAIL_PRESENT!==1 || dut.front.ctrl.read_data!==epoch)
                      $fatal(1,"live result epoch mismatch");
            8'h94: if(`MAIL_PRESENT!==1 || dut.front.ctrl.read_data!==32'(accepted_ack+1))
                      $fatal(1,"live result seq mismatch");
          endcase
        end else begin
          case(dut.front.ctrl.da[7:0])
            8'h98: begin
              written_ack_epoch<=dut.front.ctrl.dd;
              pending_ack_epoch<=1;
            end
            8'h9c: begin
              if(`MAIL_PRESENT!==1) $fatal(1,"mailbox cleared by invalid ACK");
              if(pending_ack_epoch && written_ack_epoch==epoch &&
                 dut.front.ctrl.dd==32'(accepted_ack+1))
                accepted_ack<=accepted_ack+1;
              else
                wrong_ack<=wrong_ack+1;
              pending_ack_epoch<=0;
            end
          endcase
        end
      end
    end
    if (cycle>40000) $fatal(1,"mailbox conformance timeout");
  end

  task put_line(input [21:0] address,input [511:0] data);
    @(negedge clk);
    put_addr={4'd2,address}; put_data=data; put=1;
    #1;
    while(rx_ready!==1) begin @(negedge clk); #1; end
    if(rx_error!==0) $fatal(1,"link PUT rejected at %h",address);
    @(negedge clk); put=0;
  endtask

  task load_firmware(input integer which);
    reg [511:0] line;
    for(integer i=0;i<23;i=i+1) begin
      line=which==2 ? fw_board[i] : which==1 ? fw_explicit[i] : fw_branch[i];
`ifdef C30_P2C
      for(integer j=0;j<16;j=j+1) begin
        @(negedge clk);
        fw_we=1; fw_addr=12'(i*16+j); fw_data=line[j*32+:32];
      end
      @(negedge clk); fw_we=0;
`else
      put_line(22'(i*64),line);
`endif
    end
  endtask

  task launch(input integer which,input integer a_value);
    if(active || fault || pending_ack_epoch) $fatal(1,"previous epoch failed to drain");
    @(negedge clk);
    scenario=which; activation=a_value;
    producer_count=0; sram_writes=0; mailbox_reads=0; wrong_ack=0; accepted_ack=0; backpressure=0;
    start_count=start_count+1;
    launch_cycle=cycle;
    prior_epoch=epoch;
    start=1;
    @(negedge clk); start=0;
    if(active!==1 || epoch!==prior_epoch+1) $fatal(1,"invalid next epoch active=%b previous=%0d new=%0d",active,prior_epoch,epoch);
    if(which==2) begin
      // One old producer handshake while current NPC/TC are active.
      force dut.result_valid=1'b1;
      force dut.result_epoch=prior_epoch;
      force dut.result_data=32'h58dead01;
      #1;
      if(dut.result_ready!==1) $fatal(1,"controller did not drain wrong-epoch producer");
      @(negedge clk);
      release dut.result_valid;
      release dut.result_epoch;
      release dut.result_data;
      #1;
      if(`MAIL_PRESENT!==0 || stale_drops!=1) $fatal(1,"old-epoch result published");
    end
  endtask

  task check_done(input integer expected_jobs);
    while(irq!==1) @(negedge clk);
    if(active || fault || timeout_irq || `MAIL_PRESENT ||
       producer_count!=expected_jobs || sram_writes!=2*expected_jobs ||
       mailbox_reads!=expected_jobs || wrong_ack!=3*expected_jobs ||
       accepted_ack!=expected_jobs || (scenario==3 && backpressure==0))
      $fatal(1,"incorrect finish: mode=%0d IRQ=%b jobs=%0d writes=%0d reads=%0d good=%0d bad=%0d bp=%0d",
             scenario,irq,producer_count,sram_writes,mailbox_reads,accepted_ack,wrong_ack,backpressure);
    $display("C30_MAILBOX epoch=%0d WALL=%0d TC_jobs=%0d scalar=%0d SRAM_bytes=%0d NPC_DATA_reads=%0d matched_ACK=%0d rejected_ACK=%0d backpressure_cycles=%0d stale_discarded_total=%0d",
             epoch,cycle-launch_cycle,producer_count,activation*FIRST,sram_writes*64,
             mailbox_reads,accepted_ack,wrong_ack,backpressure,stale_drops);
  endtask

  initial begin
    $readmemh("branch_tcm.hex",fw_branch); $readmemh("explicit_tcm.hex",fw_explicit);
    $readmemh("input1.hex",sram1); $readmemh("input2.hex",sram2);
    board_mode=$test$plusargs("board");
    if(board_mode) $readmemh("board_tcm.hex",fw_board);
    repeat(6) @(negedge clk);
    rst=0;
    if(board_mode) begin
      for(integer i=0;i<512;i=i+1) ddr[i]=i<257 ? sram1[i] : 512'd0;
      load_firmware(2);
      launch(1,1); check_done(1);
      if(r_count!=257 || w_count!=2 || b_count!=1 ||
         ddr[320]!=={16{32'(FIRST)}} || ddr[321]!=={16{32'(SECOND_BANK)}})
        $fatal(1,"board fixture DDR oracle differs AR beats=%0d W beats=%0d B=%0d", r_count,w_count,b_count);
      for(integer row=0;row<512;row=row+1) begin
        if(row<257 && ddr[row]!==sram1[row]) $fatal(1,"initial DDR changed");
        if(row>=257 && row!=320 && row!=321 && ddr[row]!==0) $fatal(1,"unexpected DDR write");
      end
      $display("PASS C30_MAILBOX_BOARD_IMAGE LD=%0d ST=%0d AXI_B=%0d B_DELAY=64 matched_DDR_bytes=32768",
               r_count*64,w_count*64,b_count);
      $finish;
    end
    load_firmware(0);
    for(integer i=0;i<257;i=i+1) put_line(BASE+22'(i*64),sram1[i]);
    launch(1,1); check_done(2);
    // Keep the same firmware. Updating only A switches the live NPC branch.
    for(integer i=16;i<32;i=i+1) put_line(BASE+22'(i*64),sram2[i]);
    launch(2,2); check_done(3);
    load_firmware(1);
    launch(3,2); check_done(2);
    $display("PASS C30_MAILBOX_FULL_TILE START=%0d reset_count=1 dynamic_tails=1,2",
             start_count);
    $finish;
  end
endmodule
