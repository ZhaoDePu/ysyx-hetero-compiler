`timescale 1ns/1ps
// Frozen NPC/control and P2B BRAM latency; the issue/retire test sink below
// acknowledges engine work at fixed latency to isolate firmware overhead.
module tb_c29_npc;
  reg clk=0; always #2.5 clk=~clk;
  reg rst=1, start=0;
  wire irq,active,fault,watchdog;
  wire ireq, iready, ivalid;
  wire [13:0] iaddr;
  wire [31:0] idata, epoch;
  wire [6:0] issue;
  wire [1791:0] descriptor;
  wire [223:0] tickets, issued, retired;
  reg [6:0] complete=0;
  reg [223:0] complete_ticket=0, complete_epoch=0;
  reg pending=0, valid=0;
  reg [31:0] response;
  wire [31:0] bram_word;
  assign iready=!rst && !pending && !valid;
  assign ivalid=valid;
  assign idata=valid ? response : 0;
  always @(posedge clk) begin
    if(rst) begin pending<=0; valid<=0; end
    else begin pending<=ireq && iready; valid<=pending; end
    if(pending) response<=bram_word;
  end
  z15_gen2_fw_ram #(.AW(12)) bram(
    .clk(clk),.fw_we(1'b0),.rd_en(ireq && iready),.fw_addr(12'd0),.rd_addr(iaddr[13:2]),
    .fw_data(32'd0),.fw_strb(4'd0),.rdata(bram_word));
  a12_control dut(
    .clk(clk),.rst(rst),.host_start(start),.host_serialize(1'b0),.engine_fault(1'b0),
    .tile_id(4'd2),.timeout_cycles(16'd0),.host_irq(irq),.active(active),.fault(fault),
    .timeout_irq(watchdog),.ireq(ireq),.iaddr(iaddr),.iready(iready),.ivalid(ivalid),.idata(idata),
    .mailbox(256'd0),.wake(1'b0),.epoch(epoch),
    .issue_valid(issue),.issue_ready(7'h7f),.issue_descriptor(descriptor),.issue_ticket(tickets),
    .complete(complete),.complete_epoch(complete_epoch),.complete_ticket(complete_ticket),
    .issued(issued),.retired(retired),.debug_word(6'd0),.debug_data());
  always @(posedge clk) begin
    if(rst || start) begin
      complete<=0; complete_epoch<=0; complete_ticket<=0;
    end else begin
      complete<=issue;
      for(integer q=0;q<7;q=q+1) begin
        if(issue[q]) begin
          complete_epoch[32*q+:32]<=epoch;
          complete_ticket[32*q+:32]<=tickets[32*q+:32];
        end
      end
    end
  end

  wire [31:0] staged_control={10'd0,dut.queues,dut.mb_index,dut.mb_valid,dut.dep_relative,dut.dep_valid,dut.select_q};
  wire [415:0] staged={dut.mb_target,dut.dependencies,staged_control,dut.desc};
  reg [415:0] expected[0:255];
  integer accepted=0, retired_insn=0, tcmlw=0, last_ticket_reads=0, cycle=0, launch=0;
  integer first_cycle=0, last_cycle=0, first_insn=0, last_insn=0, num_push, num_words, zero_lw, idx_limit;
  string rom, oracle;
  always @(posedge clk) begin
    cycle<=cycle+1;
    if(start) begin
      accepted<=0; retired_insn<=0; tcmlw<=0; last_ticket_reads<=0; launch<=cycle;
      first_cycle<=0; last_cycle<=0; first_insn<=0; last_insn<=0;
    end else if(active) begin
      if(fault || watchdog || (dut.push && dut.push_error)) $fatal(1,"VQ/controller fault");
      if(!dut.cpu.core_rst && !dut.cpu.halted && dut.cpu.core.debug_commit)
        retired_insn<=retired_insn+1;
      if(dut.cpu.arready && dut.cpu.want_template) tcmlw<=tcmlw+1;
      if(dut.dv && dut.ready && !dut.dw && dut.da==32'h10000068) last_ticket_reads<=last_ticket_reads+1;
      if(dut.push && dut.push_ready) begin
        if(accepted>=num_push || staged!==expected[accepted])
          $fatal(1,"staging mismatch push=%0d got=%h expected=%h",accepted,staged,expected[accepted]);
        if(accepted==0) begin first_cycle<=cycle; first_insn<=retired_insn; end
        accepted<=accepted+1; last_cycle<=cycle; last_insn<=retired_insn;
      end
    end
  end

  initial begin
    if(!$value$plusargs("rom=%s",rom) || !$value$plusargs("oracle=%s",oracle) ||
       !$value$plusargs("pushes=%d",num_push) || !$value$plusargs("words=%d",num_words))
      $fatal(1,"missing ROM/oracle geometry");
    zero_lw=$test$plusargs("no-tcm-lw");
    idx_limit=$test$plusargs("twice") ? 2 : 1;
    $readmemh(rom,bram.storage,0,num_words-1);
    if(num_push>0) $readmemh(oracle,expected,0,num_push-1);
    repeat(4) @(negedge clk);
    rst=0;
    for(integer trial=0;trial<idx_limit;trial=trial+1) begin
      @(negedge clk); start=1;
      @(negedge clk); start=0;
      wait(irq); @(negedge clk);
      if(active || fault || watchdog || accepted!=num_push || (zero_lw && tcmlw!=0) ||
         issued!==retired)
        $fatal(1,"end state accepted=%0d expected=%0d fault=%b tcmlw=%0d",accepted,num_push,fault,tcmlw);
      $display("C29_NPC_PASS epoch=%0d pushes=%0d active_cycles=%0d insns=%0d first_push_cycles=%0d interval_cycles=%0d interval_insns=%0d tcm_loads=%0d last_ticket_reads=%0d",
        epoch,accepted,cycle-launch,retired_insn,first_cycle?first_cycle-launch:0,
        last_cycle-first_cycle,last_insn-first_insn,tcmlw,last_ticket_reads);
    end
    $finish;
  end
  initial begin #10000000; $fatal(1,"simulation timeout"); end
endmodule
