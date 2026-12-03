// Replay the C28 descriptors through the frozen TC/VC job adapters.
`timescale 1ns/1ps
module tb_c28_engine;
  logic clk=0; always #2.5 clk=~clk;
  logic rst=1, issue=0, vc_cfg_we=0;
  logic [8:0] vc_cfg_addr=0;
  logic [31:0] vc_cfg_data=0;
  logic [255:0] desc=0;
  logic [31:0] ticket=0;
  wire [1:0] ready,complete,failed,valid,write_req,response_ready;
  wire [31:0] retired [0:1], epoch [0:1];
  wire [21:0] addr [0:1];
  wire [511:0] write_data [0:1];
  logic [511:0] response_data=0;
  logic response_valid=0;
  wire cfg_ready;
  integer engine, n_init, n_out, n_job, n_code, f, row, rc;
  integer job_cycles, cycles=0, read_lines=0, write_lines=0;
  logic started=0;
  logic [511:0] memory [0:32767], expected [0:32767], data_word;
  logic memory_valid [0:32767], allowed_write [0:32767];
  int checked_rows[$];
  string path;

  a12_tc_job tc(.clk(clk),.rst(rst),.issue_valid(issue && engine==0),.issue_ready(ready[0]),
    .descriptor(desc),.issue_ticket(ticket),.epoch(32'd7),.complete(complete[0]),.failed(failed[0]),
    .complete_ticket(retired[0]),.complete_epoch(epoch[0]),.mem_valid(valid[0]),.mem_write(write_req[0]),
    .mem_addr(addr[0]),.mem_wdata(write_data[0]),.mem_ready(1'b1),
    .mem_rsp_valid(response_valid && engine==0),.mem_rdata(response_data),.mem_rsp_ready(response_ready[0]));
  a12_vc_job vc(.clk(clk),.rst(rst),.issue_valid(issue && engine==1),.issue_ready(ready[1]),
    .descriptor(desc),.issue_ticket(ticket),.epoch(32'd7),.complete(complete[1]),.failed(failed[1]),
    .complete_ticket(retired[1]),.complete_epoch(epoch[1]),.cfg_we(vc_cfg_we),.cfg_addr(vc_cfg_addr),
    .cfg_data(vc_cfg_data),.cfg_ready(cfg_ready),.mem_valid(valid[1]),.mem_write(write_req[1]),
    .mem_addr(addr[1]),.mem_wdata(write_data[1]),.mem_ready(1'b1),
    .mem_rsp_valid(response_valid && engine==1),.mem_rdata(response_data),.mem_rsp_ready(response_ready[1]));

  always @(posedge clk) if (!rst && started) begin
    cycles <= cycles + 1;
    if (response_valid && response_ready[engine]) response_valid<=0;
    if (valid[engine]) begin
      if (addr[engine][21] || addr[engine][5:0]!=0) $fatal(1,"Invalid local address %06x",addr[engine]);
      if (write_req[engine]) begin
        if (allowed_write[addr[engine]>>6]!==1)
          $fatal(1,"Unexpected output address %06x",addr[engine]);
        if (write_data[engine]!==expected[addr[engine]>>6])
          $fatal(1,"Expected %h at %06x, got %h",expected[addr[engine]>>6],addr[engine],write_data[engine]);
        memory[addr[engine]>>6]<=write_data[engine];
        allowed_write[addr[engine]>>6]<=0;
        write_lines<=write_lines+1;
      end else begin
        if ((response_valid && !response_ready[engine]) || memory_valid[addr[engine]>>6]!==1)
          $fatal(1,"Overlapping or uninitialized Bond read %06x",addr[engine]);
        response_data<=memory[addr[engine]>>6];
        response_valid<=1;
        read_lines<=read_lines+1;
      end
    end
  end

  task tick; @(negedge clk); endtask
  initial begin
    if (!$value$plusargs("input=%s",path)) $fatal(1,"Missing input");
    f=$fopen(path,"r");
    if (!f) $fatal(1,"Bad input path");
    if ($fscanf(f,"%d %d %d %d %d",engine,n_init,n_out,n_job,n_code)!=5)
      $fatal(1,"Bad case header");
    for (integer i=0;i<n_init;++i) begin
      if ($fscanf(f,"%h %h",row,data_word)!=2) $fatal(1,"Bad input row");
      memory_valid[row]=1;
      memory[row]=data_word;
      expected[row]=data_word;
      checked_rows.push_back(row);
    end
    for (integer i=0;i<n_out;++i) begin
      if ($fscanf(f,"%h %h",row,data_word)!=2) $fatal(1,"Bad expected row");
      if (memory_valid[row]!==1) checked_rows.push_back(row);
      expected[row]=data_word;
      allowed_write[row]=1;
    end
    repeat(3) tick; rst=0; tick;
    for (integer i=0;i<n_code;++i) begin
      while(cfg_ready!==1) tick;
      if ($fscanf(f,"%h",vc_cfg_data)!=1) $fatal(1,"Bad VC code");
      vc_cfg_addr=9'(i); vc_cfg_we=1;
      tick; vc_cfg_we=0;
    end
    started=1;
    for (integer i=0;i<n_job;++i) begin
      while(ready[engine]!==1) tick;
      if ($fscanf(f,"%h",desc)!=1) $fatal(1,"Bad descriptor");
      ticket=32'(i+1); issue=1; job_cycles=cycles;
      tick; issue=0;
      while(complete[engine]!==1) tick;
      if (failed[engine] || retired[engine]!==ticket || epoch[engine]!==7)
        $fatal(1,"VC/TC did not retire %0d in expected epoch",i);
      $display("C28_ENGINE_JOB queue=%0d ticket=%0d cycles=%0d",engine ? 4 : 3,ticket,cycles-job_cycles);
      tick;
    end
    foreach(checked_rows[i]) begin
      row=checked_rows[i];
      if (memory[row]!==expected[row] || allowed_write[row]===1)
        $fatal(1,"Final local line mismatch at %06x",row<<6);
    end
    if (write_lines!=n_out) $fatal(1,"write count mismatch");
    $display("C28_ENGINE_STANDALONE_PASS jobs=%0d read_lines=%0d written_lines=%0d checked_bytes=%0d",
      n_job,read_lines,write_lines,checked_rows.size()*64);
    $finish;
  end
  initial begin #250000; $fatal(1,"Engine watchdog"); end
endmodule
