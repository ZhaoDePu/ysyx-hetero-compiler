`timescale 1ns/1ps
module tb_tma_fuzz;
  localparam [47:0] BASE=48'h000040000000;
  localparam integer DROWS=512,SROWS=384,RTT=80;
  reg clk=0; always #2.5 clk=~clk;
  reg rst=1,new_job=0,cancel_job=0,push=0,bench=0,negative=0,epoch_test=0;
  reg [2:0] push_q=0,mask=0;
  reg [8:0] dq=0;
  reg [95:0] dv=0;
  reg [255:0] cmd=0;
  wire ready,push_error;
  wire [31:0] ticket,epoch;
  wire [6:0] issue,busy;
  wire [1791:0] descriptors;
  wire [223:0] iticket,issued,retired;
  wire [2:0] erdy,complete,failed;
  wire [95:0] ce,ct;
  wire watchdog;
  a12_vq queues(
    .clk(clk),.rst(rst),.new_job(new_job),.cancel_job(cancel_job),.serialize(1'b0),
    .push(push),.push_q(push_q),.descriptor(cmd),.dep_valid(mask),.dep_relative(mask),
    .dep_queue(dq),.dep_value(dv),.mb_valid(1'b0),.mb_index(3'd0),.mb_target(32'd0),.mailbox(256'd0),
    .push_ready(ready),.push_error(push_error),.push_ticket(ticket),.epoch(epoch),
    .issue_valid(issue),.issue_ready({4'd0,erdy}),.issue_descriptor(descriptors),.issue_ticket(iticket),
    .complete({4'd0,complete}),.complete_epoch({128'd0,ce}),.complete_ticket({128'd0,ct}),
    .issued(issued),.retired(retired),.busy(busy),.timeout_cycles(16'd0),.watchdog(watchdog),
    .snap_queue(),.snap_ticket(),.snap_descriptor(),.snap_wait(),.snap_wait_q(),.snap_mailbox(),
    .snap_issued(),.snap_retired());
  wire arvalid,rready,awvalid,wvalid,bready,wr,rd,mem_rsp_ready;
  wire [47:0] araddr,awaddr;
  wire [4:0] arid;
  wire [63:0] wstrb;
  wire [511:0] wdata,lwd;
  wire [21:0] lwa,lra;
  reg rv=0,bv=0,sv=0;
  reg [4:0] rid=0;
  reg [511:0] response=0,sd=0;
  reg [31:0] rng;
  wire arready=bench || rng[0] || rng[7];
  wire awready=bench || rng[3] || rng[11];
  wire wready=bench || rng[5] || rng[13];
  wire swready=bench || rng[9] || rng[18];
  wire srready=!sv && (bench || rng[8] || rng[16]);
  a12_tma_engine dut(
    .clk(clk),.rst(rst),.epoch(epoch),.issue_valid(issue[2:0]),.issue_ready(erdy),
    .descriptor(descriptors[767:0]),.ticket(iticket[95:0]),.complete(complete),.failed(failed),
    .complete_epoch(ce),.complete_ticket(ct),.mpu_base({336'd0,BASE}),
    .mpu_limit({336'd0,BASE+48'(DROWS*64-1)}),.mpu_enable(8'd1),.ring_mask(0),.page_stride(0),
    .buffer_select(1'b0),.expert_req(),.expert_ack(3'd0),.expert_error(3'd0),.expert_index(),.expert_offset(96'd0),
    .arvalid(arvalid),.arready(arready),.araddr(araddr),.arid(arid),
    .rvalid(rv),.rready(rready),.rid(rid),.rdata(response),.rresp(2'd0),
    .awvalid(awvalid),.awready(awready),.awaddr(awaddr),.wvalid(wvalid),.wready(wready),.wdata(wdata),.wstrb(wstrb),
    .bvalid(bv),.bready(bready),.bresp(2'd0),
    .mem_wr(wr),.mem_wr_ready(swready),.mem_wr_addr(lwa),.mem_wr_data(lwd),
    .mem_rd(rd),.mem_rd_ready(srready),.mem_rd_addr(lra),.mem_rsp(sv),.mem_rsp_ready(mem_rsp_ready),.mem_rsp_data(sd));

  reg [511:0] ddr[0:DROWS-1],sram[0:SROWS-1],ed[0:DROWS-1],es[0:SROWS-1];
  int due[0:31], read_line[0:31], seq[0:31];
  int cycle=0,pick_id,temp,last_seq=-1,reordered=0,ar_n=0,aw_n=0,last_ar=0,first_ar=0,first_aw=0,last_aw=0;
  int addr_saved=-1,b_due=-1;
  reg [511:0] data_saved=0;
  reg data_valid=0;
  reg mpu_fault=0;
  int seed,count,which=0,fd,ret,op,a,b,n,bits,qs,rd0,rd1,rd2;
  string dir;
  always @(posedge clk) begin
    cycle<=cycle+1;
    if(!rst) begin
      rng<={rng[30:0],rng[31]^rng[21]^rng[1]^rng[0]};
      if (arvalid && arready) begin
        if(araddr<BASE || araddr>=BASE+DROWS*64 || due[arid]>=0) $fatal(1,"bad AR");
        due[arid]<=cycle+((bench || epoch_test) ? RTT : 3+int'(rng[6:1]));
        read_line[arid]<=int'((araddr-BASE)>>6);
        seq[arid]<=ar_n;
        if(!ar_n) first_ar<=cycle;
        last_ar<=cycle; ar_n<=ar_n+1;
      end
      if(rv && rready) begin
        rv<=0; due[rid]<=-1;
        if (seq[rid]<last_seq) reordered<=reordered+1;
        if (seq[rid]>last_seq) last_seq<=seq[rid];
      end
      if(!rv || (bench && rready)) begin
        pick_id=-1;
        for(integer i=0;i<32;i=i+1) begin
          temp=bench ? i : (i+int'(rng[28:24]))%32;
          if(pick_id<0 && due[temp]>=0 && due[temp]<=cycle && !(rv && temp==rid)) pick_id=temp;
        end
        if(pick_id>=0) begin
          rv<=1; rid<=5'(pick_id); response<=ddr[read_line[pick_id]];
        end
      end
      if(wr && swready) begin
        if(lwa<22'h4000 || lwa>=22'h4000+64*SROWS) $fatal(1,"bad SRAM write");
        sram[(lwa-22'h4000)>>6]<=lwd;
      end
      if(sv && mem_rsp_ready) sv<=0;
      if(rd && srready) begin
        if(lra<22'h4000 || lra>=22'h4000+64*SROWS) $fatal(1,"bad SRAM read");
        sv<=1; sd<=sram[(lra-22'h4000)>>6];
      end
      if(awvalid && awready) begin
        if(awaddr<BASE || awaddr>=BASE+DROWS*64 || addr_saved>=0) $fatal(1,"bad AW");
        addr_saved<=int'((awaddr-BASE)>>6);
        if(!aw_n) first_aw<=cycle;
        last_aw<=cycle; aw_n<=aw_n+1;
      end
      if(wvalid && wready) begin
        if(wstrb!==64'hffffffffffffffff || data_valid) $fatal(1,"bad W");
        data_saved<=wdata; data_valid<=1;
      end
      if(addr_saved>=0 && data_valid) begin
        ddr[addr_saved]<=data_saved; addr_saved<=-1; data_valid<=0;
        b_due<=cycle+(bench ? RTT : 3+int'(rng[23:19]));
      end
      if(b_due>=0 && cycle>=b_due) begin bv<=1; b_due<=-1; end
      if(bv && bready) bv<=0;
      if(|failed) mpu_fault<=1;
    end
  end

  task issue_cmd(input int q,src,dst,num,dm,qs,d0,d1,d2,input bit should_reject);
    begin
      @(negedge clk);
      cmd=0; push_q=3'(q); mask=3'(dm); dq=9'(qs); dv={32'(d2),32'(d1),32'(d0)};
      cmd[47:0]=BASE;
      cmd[79:48]=32'(64*(q==2 ? dst : src));
      cmd[101:80]=22'(16384+64*(q==2 ? src : dst));
      cmd[113:102]=12'(num-1);
      push=1;
      #1;
      while(!ready) begin @(negedge clk); #1; end
      if(push_error!==should_reject) $fatal(1,"VQ dependency checker");
      @(negedge clk); push=0;
    end
  endtask

  initial begin
    bench=$value$plusargs("bench=%d",which);
    negative=$test$plusargs("negative");
    epoch_test=$test$plusargs("epoch");
    if(!bench && !negative && !epoch_test) begin
      if(!$value$plusargs("vectors=%s",dir)) $fatal(1,"no fixture");
      fd=$fopen({dir,"/program.txt"},"r");
      ret=$fscanf(fd,"%d %d",seed,count);
      if(ret!=2) $fatal(1,"program header");
      $readmemh({dir,"/ddr.hex"},ed);
      $readmemh({dir,"/sram.hex"},es);
    end else seed=27;
    rng=32'(seed)^32'h0ba2695f;
    for(integer i=0;i<32;i=i+1) due[i]=-1;
    for(integer i=0;i<DROWS;i=i+1)
      for(integer j=0;j<16;j=j+1) ddr[i][j*32+:32]=32'(seed*1031+13*i+29*j);
    for(integer i=0;i<SROWS;i=i+1)
      for(integer j=0;j<16;j=j+1) sram[i][j*32+:32]=32'(seed*661+19*i+71*j);
    repeat(4) @(negedge clk);
    rst=0; new_job=1;
    @(negedge clk); new_job=0;
    if(bench) begin
      if(which==2) issue_cmd(2,0,0,192,0,0,0,0,0,0);
      else begin
        issue_cmd(0,0,0,192,0,0,0,0,0,0);
        if(which==1) issue_cmd(1,192,192,192,0,0,0,0,0,0);
      end
    end else if(epoch_test) begin
      issue_cmd(0,0,0,8,0,0,0,0,0,0);
      while(ar_n==0) @(negedge clk);
      cancel_job=1;
      @(negedge clk); cancel_job=0;
      repeat(RTT+4) @(negedge clk);
      new_job=1;
      @(negedge clk); new_job=0;
      issue_cmd(0,42,42,1,0,0,0,0,0,0);
    end else if(negative) begin
      issue_cmd(0,0,0,1,1,1,1,0,0,1);
      issue_cmd(0,DROWS-2,0,3,0,0,0,0,0,0);
    end else for(integer i=0;i<count;i=i+1) begin
      ret=$fscanf(fd,"%d %d %d %d %d %d %d %d %d",op,a,b,n,bits,qs,rd0,rd1,rd2);
      if(ret!=9) $fatal(1,"command EOF");
      issue_cmd(op,a,b,n,bits,qs,rd0,rd1,rd2,0);
    end
    while(|busy) @(negedge clk);
    if(epoch!=(epoch_test ? 4 : 2) || issued!==retired || watchdog || mpu_fault!==negative) $fatal(1,"epoch/ticket/fault");
    if(bench) begin
      $display("C27_TMA_V1 mode=%0d total=%0d ar=%0d ar_first=%0d ar_last=%0d aw=%0d aw_first=%0d aw_last=%0d",
               which,cycle-5,ar_n,first_ar,last_ar,aw_n,first_aw,last_aw);
    end else if(epoch_test) begin
      if(ar_n<2 || retired[31:0]!=1 || sram[42]!==ddr[42]) $fatal(1,"fresh epoch payload");
      for(integer i=0;i<SROWS;i=i+1)
        for(integer j=0;j<16;j=j+1)
          if(i!=42 && sram[i][j*32+:32]!==32'(seed*661+19*i+71*j)) $fatal(1,"stale epoch write");
      $display("C27_FROZEN_EPOCH_PASS old_epoch=2 new_epoch=4 retired=1");
    end else if(negative) begin
      if(ar_n || aw_n || sram[0][31:0]!==32'(seed*661)) $fatal(1,"MPU had side effects");
      $display("C27_FROZEN_NEGATIVE_PASS mpu=1 forward_wait=1");
    end else begin
      for(integer i=0;i<DROWS;i=i+1) if(ddr[i]!==ed[i]) $fatal(1,"DDR row %0d",i);
      for(integer i=0;i<SROWS;i=i+1) if(sram[i]!==es[i]) $fatal(1,"SRAM row %0d",i);
      $display("C27_FROZEN_TILE_SUBSET_PASS seed=%0d bytes=%0d reordered=%0d epoch=%0d",
               seed,64*(DROWS+SROWS),reordered,epoch);
    end
    $finish;
  end
  initial begin #2000000; $fatal(1,"timeout"); end
endmodule
