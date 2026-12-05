// Transport and event probes only; all execution is inside the frozen Tile.
module stage_tb (
  input wire [47:0] ddr_base,ddr_limit,
  input wire clk,rst,host_start,host_serialize,
  output wire irq,active,fault,timeout_irq, output wire [31:0] epoch,
  input wire sc_prog_we,input wire [8:0] sc_prog_addr,input wire [31:0] sc_prog_data,
  input wire sc_bench_enable,output wire [31:0] bench_sc_cycles,
  input wire fw_tcm_we, input wire [11:0] fw_tcm_addr,input wire [31:0] fw_tcm_data,
  input wire vc_cfg_we,
`ifdef P3_TWO_PAGES
  input wire [9:0] vc_cfg_addr,
`else
  input wire [8:0] vc_cfg_addr,
`endif
  input wire [31:0] vc_cfg_data,
  output wire vc_cfg_ready,
  input wire rx_valid, input wire [25:0] rx_addr,input wire [511:0] rx_data,
  output wire rx_ready,rx_error,
  output wire arvalid,input wire arready,output wire [47:0] araddr,
  output wire [7:0] arlen,output wire [4:0] arid,
  input wire rvalid,output wire rready,input wire [4:0] rid,
  input wire [511:0] rdata,input wire rlast,
  output wire awvalid,input wire awready,output wire [47:0] awaddr,output wire [7:0] awlen,
  output wire wvalid,input wire wready,output wire [511:0] wdata,output wire [63:0] wstrb,output wire wlast,
  input wire bvalid,input wire [1:0] bresp,output wire bready,
  output wire bench_push,output wire [2:0] bench_queue,
  output wire bench_tc_busy,bench_tc_panel,bench_tc_done,
  output wire bench_tc_result,output wire [31:0] bench_result_word,bench_result_epoch,
  output wire bench_mailbox_ack,output wire [31:0] bench_ack_word,
  output wire bench_vc_busy,bench_tma_busy,bench_npc_live,
  output wire bench_debug, output reg [11:0] bench_fault_flags,
  output wire [8:0] bench_vc_pc,
  output wire bench_vc_issue, output wire [10:0] bench_vc_tag,
  output wire [2:0] bench_cpu_kind,
  output wire bench_compute_store,bench_compute_is_vc,
  output wire [21:0] bench_compute_addr,output wire [511:0] bench_compute_data
);
  valence_s28_gen2_tile_top dut (
`ifdef PROJECTION_FPGA
    .fw_tcm_we(fw_tcm_we),.fw_tcm_addr(fw_tcm_addr),.fw_tcm_data(fw_tcm_data),.fw_tcm_strb(4'hf),
`endif
    .clk(clk),.rst(rst),.host_start(host_start),.host_serialize(host_serialize),.tile_id(4'd0),
    .timeout_cycles(sc_bench_enable ? 16'd0 : 16'd65535),.host_irq(irq),.active(active),.fault(fault),.timeout_irq(timeout_irq),
    .debug_word(6'd0),.debug_data(),.epoch(epoch),
    .mpu_base({336'd0,ddr_base}),.mpu_limit({336'd0,ddr_limit}),.mpu_enable(8'd1),
    .ring_mask(32'd0),.page_stride(32'd0),.buffer_select(1'b0),.expert_req(),.expert_ack(3'd0),
    .expert_error(3'd0),.expert_index(),.expert_offset(96'd0),
    .arvalid(arvalid),.arready(arready),.araddr(araddr),.arlen(arlen),.arid(arid),
    .rvalid(rvalid),.rready(rready),.rid(rid),.rdata(rdata),.rresp(2'd0),.rlast(rlast),
    .awvalid(awvalid),.awready(awready),.awaddr(awaddr),.awlen(awlen),.wvalid(wvalid),
    .wready(wready),.wdata(wdata),.wstrb(wstrb),.wlast(wlast),.bvalid(bvalid),.bready(bready),.bresp(bresp),
    .rx_valid(rx_valid),.rx_ready(rx_ready),.rx_error(rx_error),.rx_addr(rx_addr),.rx_epoch(epoch),
    .rx_data(rx_data),.rx_mask(64'hffffffffffffffff),.rx_signal(1'b0),.rx_mailbox(3'd0),.rx_delta(32'd0),
    .arrive(1'b0),.barrier_valid(),.barrier_ready(1'b1),.barrier_epoch(),
    .release_valid(1'b0),.release_epoch(32'd0),.released(),
    .vc_cfg_we(vc_cfg_we),.vc_cfg_addr(vc_cfg_addr),.vc_cfg_data(vc_cfg_data),.vc_cfg_ready(vc_cfg_ready),
    .sc_prog_we(sc_prog_we),.sc_prog_waddr(sc_prog_addr),.sc_prog_wdata(sc_prog_data),.sc_cycles(bench_sc_cycles),.sc_fetches(),.sc_writes(),.sc_warps(),
    .net_issue(),.net_ready(1'b0),.net_descriptor(),.net_ticket(),.net_complete(1'b0),
    .net_complete_ticket(32'd0),.net_complete_epoch(32'd0));
  assign bench_push=dut.front.ctrl.push && dut.front.ctrl.push_ready;
  assign bench_queue=dut.front.ctrl.select_q;
  assign bench_tc_busy=dut.tc.state!=0;
  assign bench_tc_panel=dut.tc.pair.fire;
  assign bench_tc_done=dut.tc.complete;
  assign bench_tc_result=dut.result_valid && dut.result_ready;
  assign bench_result_word=dut.result_data;
  assign bench_result_epoch=dut.result_epoch;
  assign bench_mailbox_ack= dut.front.ctrl.dv && dut.front.ctrl.dw &&
                            dut.front.ctrl.da==32'h1000009c && dut.front.ctrl.ready;
  assign bench_ack_word=dut.front.ctrl.dd;
`ifdef C41_A15
  assign bench_vc_busy=dut.vc.state!=0;
  assign bench_vc_pc=dut.vc.vc.pc;
  assign bench_vc_issue=dut.issue[1] && dut.ready[1];
  assign bench_vc_tag=dut.desc[322] ? 11'd1024 :
       {1'b0,dut.desc[323],dut.desc[264:256]};
`else
  assign bench_vc_busy=(dut.vc.legacy.state!=0 || dut.vc.quant_owner);
  assign bench_tma_busy=|dut.front.tma.active;
  assign bench_npc_live=dut.front.ctrl.active && !dut.front.ctrl.halted;
  assign bench_vc_pc=dut.vc.legacy.vc.pc;
  assign bench_vc_issue=dut.vc.take;
  assign bench_vc_tag=dut.vc.descriptor[66] ? 11'd1024 :
       {1'b0,dut.vc.descriptor[67],dut.vc.descriptor[8:0]};
`endif
  wire c38_dv=dut.front.ctrl.dv, c38_dw=dut.front.ctrl.dw;
  wire [31:0] c38_da=dut.front.ctrl.da;
  assign bench_cpu_kind=!bench_npc_live ? 3'd6 :
       !c38_dv ? 3'd0 : c38_da<32'h4000 ? 3'd1 :
       c38_da==32'h10000084 && !c38_dw ? 3'd2 :
       c38_da>=32'h10000088 ? 3'd3 :
       c38_da==32'h10000064 ? 3'd4 : 3'd5;
  always @(posedge clk) begin
    if (rst || host_start) bench_fault_flags <= 0;
    else bench_fault_flags <= bench_fault_flags | {2'd0,
`ifdef C41_A15
        dut.vc.vc_fault,dut.vc.io_fault,
`else
        dut.vc.legacy.vc_fault,dut.vc.legacy.io_fault,
`endif
        dut.front.ctrl.error && dut.front.ctrl.dv,dut.front.ctrl.trap,
        dut.front.t_failed,dut.sc_fail,dut.vc_fail,dut.tc_fail};
  end
  assign bench_compute_store=dut.compute_valid && dut.compute_ready && dut.compute_write;
  assign bench_compute_is_vc=dut.choose_vc;
  assign bench_compute_addr=dut.choose_vc ? dut.vc_addr:dut.tc_addr;
  assign bench_compute_data=dut.choose_vc ? dut.vc_wdata:dut.tc_wdata;
  assign bench_debug=dut.tc.mem_valid;
endmodule
