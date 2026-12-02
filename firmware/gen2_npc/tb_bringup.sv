module tb_bringup;
  reg clk=0;
  always #5 clk=~clk;
  reg rst=1,start=0,serialize=0,stall=0;
  wire irq,active,fault,watchdog,ireq;
  wire [13:0] iaddr;
  reg ivalid=0;
  reg [31:0] idata=0;
  wire [31:0] epoch;
  wire [6:0] issue;
  reg [6:0] done=0,ready;
  wire [1791:0] desc;
  wire [223:0] ticket,issued,retired;
  reg [223:0] complete_epoch=0,complete_ticket=0;
  reg [31:0] image[0:4095];
  reg [31:0] value[0:6],serial_ref[0:6];
  integer pending[0:6];
  integer cyc=0,started=0,prefix,width,desc_limit;
  reg [31:0] lfsr;
  string path;
  a12_control dut(clk,rst,start,serialize,1'b0,4'd0,16'd80,irq,active,fault,watchdog,
      ireq,iaddr,1'b1,ivalid,idata,256'd0,1'b0,epoch,issue,ready,desc,ticket,done,
      complete_epoch,complete_ticket,issued,retired,6'd0,);
  always @* begin
    for (integer q=0;q<7;q=q+1) ready[q]=!stall && pending[q]==0;
  end
  always @(posedge clk) begin
    cyc <= cyc + 1;
    ivalid<=ireq;
    if (ireq) idata<=image[iaddr[13:2]];
    done<=0;
    if (rst || start) begin
      lfsr<=32'hac4fa329;
      for(integer q=0;q<7;q=q+1) begin pending[q]<=0; value[q]<=0; end
    end else begin
      lfsr<={lfsr[30:0],lfsr[31]^lfsr[6]^lfsr[2]^lfsr[0]};
      for(integer q=0;q<7;q=q+1) begin
        if (pending[q]) begin
          pending[q]<=pending[q]-1;
          if(pending[q]==1) done[q]<=1;
        end
        if(issue[q]&&ready[q]) begin
          if ((^desc[256*q +: 256])===1'bx) $fatal(1,"unknown descriptor");
          if (q==2 && width==0 && retired[31:0]!=1) $fatal(1,"store before load retirement");
          if (q==6 && desc[q*256+:32]==(32'h10000|prefix) &&
              retired[32*4+:32]!=(2+(prefix==4 ? 0 : prefix)))
              $fatal(1,"published before VC bounded replay");
          pending[q]<=3+{29'd0,lfsr[3*q+:3]};
          complete_epoch[q*32+:32]<=epoch;
          complete_ticket[q*32+:32]<=ticket[q*32+:32];
          value[q]<=value[q]+desc[q*256+:32];
        end
      end
    end
  end
  task run(input bit sync,input bit expected_fault);
    begin
      @(negedge clk); serialize=sync; start=1; started=cyc;
      @(negedge clk); start=0;
      for(integer k=0;k<15000;k=k+1) begin
        @(negedge clk);
        if(irq) k=15000;
      end
      if(!irq || fault!==expected_fault) $fatal(1,"bad finish: irq %b fault %b",irq,fault);
      $display("NPC mode_width=%0d prefix=%0d serialize=%0d stall=%0d cycles=%0d",
               width,prefix,sync,stall,cyc-started);
    end
  endtask
  initial begin
    if(!$value$plusargs("firmware=%s",path) || !$value$plusargs("words=%d",desc_limit)) $fatal(1,"missing image");
    $readmemh(path,image,0,desc_limit-1);
    prefix=image[258]; width=image[259];
    repeat(3) @(negedge clk);
    rst=0;
    run(0,0);
    if(width==4) begin
      for(integer q=0;q<7;q=q+1)
        if (issued[q*32+:32]!=(q==4 ? 2+(prefix==4 ? 0 : prefix) : q==6 ? 2+(prefix>0) : 2))
          $fatal(1,"missing queue work q=%0d",q);
    end else if(issued[31:0]!=1 || issued[95:64]!=1) $fatal(1,"bad TMA fixture");
    for(integer q=0;q<7;q=q+1) serial_ref[q]=value[q];
    run(1,0);
    for(integer q=0;q<7;q=q+1) if(serial_ref[q]!==value[q]) $fatal(1,"serialize diverged");
    stall=1; run(0,1);
    if(!watchdog) $fatal(1,"watchdog not asserted");
    $display("C25_NPC_FIRMWARE_PASS");
    $finish;
  end
endmodule
