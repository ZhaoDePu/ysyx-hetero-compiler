
`timescale 1ns/1ps
module tb_c28_tma;
  parameter integer SROWS=384, DROWS=512;
  localparam [47:0] BASE=48'h000040000000;
  localparam [21:0] LOCAL_BASE=22'h4000;
  localparam integer RTT=80, AXI_RECORDS=32768, LONG_BEATS=16384;
  logic clk=0; always #2.5 clk=~clk;
  logic rst=1,new_job=0,cancel_job=0,push=0;
  logic [2:0] push_q=0,mask=0;
  logic [8:0] dq=0;
  logic [95:0] dv=0;
  logic [255:0] cmd=0;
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
  wire [7:0] arlen,awlen;
  wire wlast;
  wire [63:0] wstrb;
  wire [511:0] wdata,lwd;
  wire [21:0] lwa,lra;
  logic rv=0,rlast=0,bv=0,sv=0;
  logic [4:0] rid=0;
  logic [511:0] response=0,sd=0;
  logic [31:0] rng;
  bit benchmark,negative,epoch_test,bond_gap;
  wire arready=!rst && (benchmark ? |rng[4:0] : rng[0] || rng[7]);
  wire awready=!rst && (benchmark ? |rng[9:5] : rng[3] || rng[11]);
  wire wready=!rst && (benchmark ? |rng[14:10] : rng[5] || rng[13]);
  wire swready=!rst && (benchmark ? |rng[19:15] : rng[9] || rng[18]);
  // 1-cycle ordered SRAM-return pipe. bond_gap is a throughput sensitivity
  // test with no refill on the return cycle, not a whole-Tile Bond model.
  wire srready=!rst && (!sv || (!bond_gap && mem_rsp_ready)) &&
               (benchmark ? 1'b1 : rng[8] || rng[16]);

`ifdef TMA_V2
  localparam integer VERSION=2;
  a12_tma_engine_v2 dut(
    .arlen(arlen),.awlen(awlen),.rlast(rlast),.wlast(wlast),
    .read_beats(),.written_beats(),.peak_read_ids(),.peak_write_bursts(),
`else
  localparam integer VERSION=1;
  assign arlen=0;
  assign awlen=0;
  assign wlast=wvalid;
  a12_tma_engine dut(
`endif
    .clk(clk),.rst(rst),.epoch(epoch),.issue_valid(issue[2:0]),.issue_ready(erdy),
    .descriptor(descriptors[767:0]),.ticket(iticket[95:0]),.complete(complete),.failed(failed),
    .complete_epoch(ce),.complete_ticket(ct),.mpu_base({336'd0,BASE}),
    .mpu_limit({336'd0,BASE+48'(DROWS*64-1)}),.mpu_enable(8'd1),.ring_mask(0),.page_stride(0),
    .buffer_select(1'b0),.expert_req(),.expert_ack(3'd0),.expert_error(3'd0),.expert_index(),.expert_offset(96'd0),
    .arvalid(arvalid),.arready(arready),.araddr(araddr),.arid(arid),
    .rvalid(rv),.rready(rready),.rid(rid),.rdata(response),.rresp(2'd0),
    .awvalid(awvalid),.awready(awready),.awaddr(awaddr),
    .wvalid(wvalid),.wready(wready),.wdata(wdata),.wstrb(wstrb),
    .bvalid(bv),.bready(bready),.bresp(2'd0),
    .mem_wr(wr),.mem_wr_ready(swready),.mem_wr_addr(lwa),.mem_wr_data(lwd),
    .mem_rd(rd),.mem_rd_ready(srready),.mem_rd_addr(lra),.mem_rsp(sv),.mem_rsp_ready(mem_rsp_ready),.mem_rsp_data(sd));

  logic [511:0] ddr[0:DROWS-1],sram[0:SROWS-1],ed[0:DROWS-1],es[0:SROWS-1];
  logic [511:0] shard[0:511];
  int r_due[0:31], r_line[0:31], r_left[0:31], r_seq[0:31];
  int w_line[0:AXI_RECORDS-1], w_left[0:AXI_RECORDS-1], b_due[0:AXI_RECORDS-1];
  logic [511:0] pending_data[0:AXI_RECORDS-1];
  logic [63:0] pending_strb[0:AXI_RECORDS-1];
  logic pending_last[0:AXI_RECORDS-1];
  int cycle=0,read_accepted=0,read_returned=0,reordered=0,max_seen_seq=-1;
  int ar_count=0,aw_count=0,w_count=0,w_applied=0,w_finished=0,b_count=0;
  int peak_reads=0,peak_writes=0,max_ar_len=0,max_aw_len=0;
  int pick_id,temp,active_reads,last_b=-1,first_data=-1,last_data=-1,start_cycle,store_retired=0;
  wire [31:0] axi_live_mask;
  bit mpu_fault=0;
  int seed,count,mode=0,fd,ret,op,a,b,n,bits,qs,rd0,rd1,rd2,beats,probe_addr=0;
  string dir,shard_path;

  always @(posedge clk) begin
    cycle<=cycle+1;
    if(!rst) begin
      rng<={rng[30:0],rng[31]^rng[21]^rng[1]^rng[0]};
      if ((^{arvalid,awvalid,wvalid,bready,rready,wr,rd,complete,failed})===1'bx)
        $fatal(1,"unknown active control");
      if(arvalid && arready) begin
        if ((^{araddr,arlen,arid})===1'bx || araddr[5:0]!=0 ||
            araddr<BASE || araddr+64*(int'(arlen)+1)>BASE+DROWS*64 ||
            int'(araddr[11:0])+64*(int'(arlen)+1)>4096 ||
            arlen>15 || r_left[arid]!=0)
          $fatal(1,"illegal AR / busy ID");
        r_due[arid]<=cycle+RTT+((benchmark || epoch_test) ? 0 : int'(rng[7:4]));
        r_line[arid]<=int'((araddr-BASE)>>6);
        r_left[arid]<=int'(arlen)+1;
        r_seq[arid]<=ar_count;
        ar_count<=ar_count+1;
        read_accepted<=read_accepted+int'(arlen)+1;
        if(int'(arlen)+1>max_ar_len) max_ar_len<=int'(arlen)+1;
      end
      if(rv && rready) begin
        if (r_left[rid]<1 || rlast!==(r_left[rid]==1)) $fatal(1,"R burst accounting");
        r_left[rid]<=r_left[rid]-1;
        r_line[rid]<=r_line[rid]+1;
        read_returned<=read_returned+1;
        if (rlast && r_seq[rid]<max_seen_seq) reordered<=reordered+1;
        if (rlast && r_seq[rid]>max_seen_seq) max_seen_seq<=r_seq[rid];
      end
      if(!rv || rready) begin
        rv<=0;
        pick_id=-1;
        active_reads=0;
        for(integer i=0;i<32;i=i+1) begin
          temp=(i+int'(rng[28:24]))%32;
          if(r_left[i]>0) active_reads=active_reads+1;
          if(pick_id<0 && r_left[temp]>(rv && temp==rid ? 1 : 0) && r_due[temp]<=cycle)
            pick_id=temp;
        end
        if(active_reads>peak_reads) peak_reads<=active_reads;
        if(pick_id>=0 && (benchmark ? |rng[24:20] : rng[10] || rng[21])) begin
          // IDs can overtake one another. Beats within an ID advance only on the prior handshake.
          rv<=1;
          rid<=5'(pick_id);
          rlast<=r_left[pick_id]==(rv && pick_id==rid ? 2 : 1);
          response<=ddr[r_line[pick_id]+(rv && pick_id==rid ? 1 : 0)];
        end
      end
      if(wr && swready) begin
        if(lwa<LOCAL_BASE || lwa>=LOCAL_BASE+64*SROWS || lwa[5:0]!=0)
          $fatal(1,"bad SRAM write");
        sram[(lwa-LOCAL_BASE)>>6]<=lwd;
        if(benchmark && mode%2==0) begin
          if(first_data<0) first_data<=cycle;
          last_data<=cycle;
        end
      end
      if(sv && mem_rsp_ready) sv<=0;
      if(rd && srready) begin
        if(lra<LOCAL_BASE || lra>=LOCAL_BASE+64*SROWS || lra[5:0]!=0)
          $fatal(1,"bad SRAM read");
        sv<=1;
        sd<=sram[(lra-LOCAL_BASE)>>6];
      end
      if(awvalid && awready) begin
        if ((^{awaddr,awlen})===1'bx || awaddr[5:0]!=0 || awaddr<BASE ||
            awaddr+64*(int'(awlen)+1)>BASE+DROWS*64 ||
            int'(awaddr[11:0])+64*(int'(awlen)+1)>4096 ||
            awlen>15 || aw_count>=AXI_RECORDS)
          $fatal(1,"illegal AW");
        w_line[aw_count]<=int'((awaddr-BASE)>>6);
        w_left[aw_count]<=int'(awlen)+1;
        aw_count<=aw_count+1;
        if(int'(awlen)+1>max_aw_len) max_aw_len<=int'(awlen)+1;
      end
      if(wvalid && wready) begin
        if(w_count>=AXI_RECORDS || (^wlast)===1'bx || wstrb!==64'hffffffffffffffff)
          $fatal(1,"bad W");
        pending_data[w_count]<=wdata;
        pending_last[w_count]<=wlast;
        pending_strb[w_count]<=wstrb;
        w_count<=w_count+1;
        if(benchmark && mode%2==1) begin
          if(first_data<0) first_data<=cycle;
          last_data<=cycle;
        end
      end
      if(aw_count-b_count>peak_writes) peak_writes<=aw_count-b_count;
      // W may arrive before AW. Match in stream order without coupling AWREADY to WREADY.
      if(w_applied<w_count && w_finished<aw_count) begin
        if(pending_last[w_applied]!==(w_left[w_finished]==1) ||
           pending_strb[w_applied]!==64'hffffffffffffffff) $fatal(1,"bad WLAST/stride");
        ddr[w_line[w_finished]]<=pending_data[w_applied];
        w_applied<=w_applied+1;
        w_line[w_finished]<=w_line[w_finished]+1;
        w_left[w_finished]<=w_left[w_finished]-1;
        if(pending_last[w_applied]) begin
          b_due[w_finished]<=cycle+RTT+(benchmark ? 0 : int'(rng[23:19]));
          w_finished<=w_finished+1;
        end
      end
      if(!bv || bready) begin
        bv<=0;
        if(b_count+(bv ? 1 : 0)<w_finished && b_due[b_count+(bv ? 1 : 0)]<=cycle &&
           (benchmark ? |rng[29:25] : rng[13] || rng[27])) bv<=1;
      end
      if(bv && bready) begin
        b_count<=b_count+1;
        last_b<=cycle;
      end
      if(complete[2]) begin
        if(b_count!=aw_count || w_applied!=w_count || last_b<0 || cycle<=last_b)
          $fatal(1,"store completed before final AXI B");
        store_retired<=store_retired+1;
      end
      if(|failed) mpu_fault<=1;
    end
  end

  task automatic issue_cmd(input int q,ext_row,loc_row,width,rows,dm,qs,d0,d1,d2,input bit should_reject);
    begin
      @(negedge clk);
      cmd=0; push_q=3'(q); mask=3'(dm); dq=9'(qs); dv={32'(d2),32'(d1),32'(d0)};
      cmd[47:0]=BASE;
      cmd[79:48]=32'(64*ext_row);
      cmd[101:80]=22'(int'(LOCAL_BASE)+64*loc_row);
      cmd[113:102]=12'(width-1);
      cmd[125:114]=12'(rows-1);
      cmd[161:138]=24'(64*width);
      cmd[207:186]=22'(64*width);
      push=1;
      #1;
      while(!ready) begin @(negedge clk); #1; end
      if(push_error!==should_reject) $fatal(1,"VQ dependency checker");
      @(negedge clk); push=0;
    end
  endtask

  initial begin
    benchmark=$value$plusargs("bench=%d",mode);
    negative=$test$plusargs("negative");
    epoch_test=$test$plusargs("epoch");
    bond_gap=$test$plusargs("bond-gap");
    if(!benchmark && !negative && !epoch_test) begin
      if(!$value$plusargs("vectors=%s",dir)) $fatal(1,"no fixture");
      fd=$fopen({dir,"/program.txt"},"r");
      if(!fd) $fatal(1,"program open");
      ret=$fscanf(fd,"%d %d",seed,count);
      if(ret!=2) $fatal(1,"program header");
      $readmemh({dir,"/ddr.hex"},ed);
      $readmemh({dir,"/sram.hex"},es);
    end else seed=27;
    rng=32'(seed)^32'h0ba2695f;
    for(integer i=0;i<32;i=i+1) r_left[i]=0;
    for(integer i=0;i<DROWS;i=i+1)
      for(integer j=0;j<16;j=j+1) ddr[i][j*32+:32]=32'(seed*1031+13*i+29*j);
    for(integer i=0;i<SROWS;i=i+1)
      for(integer j=0;j<16;j=j+1) sram[i][j*32+:32]=32'(seed*661+19*i+71*j);
    if(benchmark) begin
      if(mode==0 || mode==1) begin
        beats=LONG_BEATS;
        if(SROWS<beats || DROWS<beats) $fatal(1,"use the benchmark dimensions");
      end else if(mode==2 || mode==3) begin
        if(!$value$plusargs("shard=%s",shard_path) ||
           !$value$plusargs("beats=%d",beats) || beats<1 || beats>512)
          $fatal(1,"missing real shard data");
        $readmemh(shard_path,shard,0,beats-1);
        // A tiny real fragment crosses an AXI 4 KiB boundary to exercise the burst splitter.
        probe_addr=62;
        for(integer i=0;i<beats;i=i+1) begin
          if(mode==2) ddr[probe_addr+i]=shard[i];
          else sram[i]=shard[i];
        end
      end else $fatal(1,"unrecognized benchmark");
    end
    repeat(4) @(negedge clk);
    rst=0; new_job=1;
    @(negedge clk); new_job=0;
    start_cycle=cycle;
    if(benchmark) begin
      case(mode)
        0: begin
          issue_cmd(0,0,0,256,32,0,0,0,0,0,0);
          issue_cmd(1,8192,8192,256,32,0,0,0,0,0,0);
        end
        1: issue_cmd(2,0,0,256,64,0,0,0,0,0,0);
        2: issue_cmd(0,probe_addr,0,beats,1,0,0,0,0,0,0);
        3: issue_cmd(2,probe_addr,0,beats,1,0,0,0,0,0,0);
      endcase
    end else if(epoch_test) begin
      issue_cmd(0,0,0,8,1,0,0,0,0,0,0);
      while(ar_count==0) @(negedge clk);
      cancel_job=1;
      @(negedge clk); cancel_job=0;
      repeat(RTT+32) @(negedge clk);
      new_job=1;
      @(negedge clk); new_job=0;
      issue_cmd(0,42,42,1,1,0,0,0,0,0,0);
    end else if(negative) begin
      issue_cmd(0,0,0,1,1,1,1,1,0,0,1);
      issue_cmd(0,DROWS-2,0,3,1,0,0,0,0,0,0);
    end else begin
      for(integer i=0;i<count;i=i+1) begin
        ret=$fscanf(fd,"%d %d %d %d %d %d %d %d %d",op,a,b,n,bits,qs,rd0,rd1,rd2);
        if(ret!=9) $fatal(1,"command EOF");
        issue_cmd(op,op==2 ? b : a,op==2 ? a : b,n,1,bits,qs,rd0,rd1,rd2,0);
      end
      $fclose(fd);
    end
    while(|busy) @(negedge clk);
    if(epoch!=(epoch_test ? 4 : 2) || issued!==retired || watchdog || mpu_fault!==negative ||
       read_accepted!=read_returned || aw_count!=b_count || w_count!=w_applied)
      $fatal(1,"epoch/ticket/AXI/fault");
    if(benchmark) begin
      if (mode%2==0 && (read_accepted!=beats || aw_count!=0) ||
          mode%2==1 && (w_count!=beats || ar_count!=0 || store_retired!=1))
        $fatal(1,"benchmark traffic mismatch");
      for(integer i=0;i<beats;i=i+1) begin
        if(mode%2==0) begin
          if(sram[i]!==ddr[probe_addr+i]) $fatal(1,"load differs at row %0d",i);
        end else begin
          if(ddr[probe_addr+i]!==sram[i]) $fatal(1,"store differs at row %0d",i);
        end
      end
      $display("C28_TMA_BENCH version=%0d mode=%0d bond_gap=%0d rtt=%0d bytes=%0d cycles=%0d active=%0d ar=%0d aw=%0d max_ar=%0d max_aw=%0d peak_r=%0d peak_w=%0d reorder=%0d",
               VERSION,mode,bond_gap,RTT,64*beats,cycle-start_cycle,last_data-first_data+1,
               ar_count,aw_count,max_ar_len,max_aw_len,peak_reads,peak_writes,reordered);
    end else if(epoch_test) begin
      if(ar_count<2 || retired[31:0]!=1 || sram[42]!==ddr[42]) $fatal(1,"fresh epoch payload");
      for(integer i=0;i<SROWS;i=i+1)
        for(integer j=0;j<16;j=j+1)
          if(i!=42 && sram[i][j*32+:32]!==32'(seed*661+19*i+71*j)) $fatal(1,"stale epoch write");
      $display("C28_FROZEN_EPOCH_PASS version=%0d old_epoch=2 new_epoch=4",VERSION);
    end else if(negative) begin
      if(ar_count || aw_count || sram[0][31:0]!==32'(seed*661)) $fatal(1,"MPU had side effects");
      $display("C28_FROZEN_NEGATIVE_PASS version=%0d mpu=1 forward_wait=1",VERSION);
    end else begin
      for(integer i=0;i<DROWS;i=i+1) if(ddr[i]!==ed[i]) $fatal(1,"DDR row %0d",i);
      for(integer i=0;i<SROWS;i=i+1) if(sram[i]!==es[i]) $fatal(1,"SRAM row %0d",i);
      $display("C28_TMA_FUZZ_PASS version=%0d seed=%0d bytes=%0d cycles=%0d ar=%0d aw=%0d max_ar=%0d max_aw=%0d reorder=%0d stores=%0d",
               VERSION,seed,64*(DROWS+SROWS),cycle-start_cycle,ar_count,aw_count,max_ar_len,max_aw_len,reordered,store_retired);
    end
    $finish;
  end
  initial begin #15000000; $fatal(1,"timeout"); end
endmodule
