module tb_pv_split;
  reg clk=0;
  always #5 clk=~clk;
  reg rst=1, cmd=0, valid=0, take=0, first=1, last=0, fold;
  reg [4:0] m;
  reg [1:0] group_code;
  reg [511:0] ap;
  reg [1023:0] b0, b1;
  reg [255:0] a_scale;
  wire ready, out, panel_ready, error, slot;
  wire [3:0] row;
  wire [1535:0] result;
  wire [31:0] overflow;
  reg [511:0] a_all[0:63];
  reg [1023:0] b0_all[0:31], b1_all[0:31];
  reg [2047:0] want[0:7], corrected[0:7], v_sum[0:0];
  reg signed [63:0] raw, fixup, got;
  int f, g, rows, n, fd, cycle=0, start_cycle, switch_cycle, first_row_cycle;
  string dir;
  always @(posedge clk) cycle <= cycle + 1;

  a12_tc_wave1 dut(clk,rst,cmd,ready,error,m,fold,group_code,10'd32,10'd32,1'b0,first,last,
      6'd0,128'd0,256'd0,4'ha,{32{16'd127}},2'd2,a_scale,8'd14,
      valid,panel_ready,ap,b0,b1,out,take,slot,row,result,overflow);

  initial begin
    if (!$value$plusargs("vectors=%s",dir)) $fatal(1,"missing fixture");
    fd=$fopen({dir,"/shape.txt"},"r");
    if ($fscanf(fd,"%d %d %d",rows,g,f)!=3) $fatal(1,"shape");
    $fclose(fd);
    m=5'(rows); fold=f==2; group_code=g==128 ? 2'd2 : g==64 ? 2'd1 : 2'd0;
    n=g/(4*f);
    $readmemh({dir,"/a.hex"},a_all,0,2*n-1);
    $readmemh({dir,"/b0.hex"},b0_all,0,n-1);
    $readmemh({dir,"/b1.hex"},b1_all,0,n-1);
    $readmemh({dir,"/raw.hex"},want,0,rows-1);
    $readmemh({dir,"/corrected.hex"},corrected,0,rows-1);
    $readmemh({dir,"/sum.hex"},v_sum);
    repeat (3) @(negedge clk);
    rst=0;
    for (integer pass=0;pass<2;pass=pass+1) begin
      first=pass==0; last=pass==1;
      a_scale=pass==0 ? {16{16'd135}} : {16{16'd127}};
      @(negedge clk);
      while (!ready) @(negedge clk);
      if (pass==0) start_cycle=cycle; else switch_cycle=cycle;
      cmd=1; @(negedge clk); cmd=0;
      while (!panel_ready) @(negedge clk);
      for (integer i=0;i<n;i=i+1) begin
        ap=a_all[pass*n+i]; b0=b0_all[i]; b1=b1_all[i]; valid=1;
        @(negedge clk);
      end
      valid=0;
    end
    for (integer r=0;r<rows;r=r+1) begin
      while (!out) @(negedge clk);
      if (r==0) first_row_cycle=cycle;
      if (error!==0 || overflow!==0 || row!==4'(r)) $fatal(1,"status at row %0d",r);
      for (integer c=0;c<32;c=c+1) begin
        raw={{16{result[48*c+47]}},result[48*c+:48]};
        fixup=$signed(v_sum[0][64*c+:64])*64'sd32896;
        got=raw+fixup;
        if (raw!==want[r][64*c+:64] || got!==corrected[r][64*c+:64])
          $fatal(1,"row=%0d col=%0d raw=%0d fixed=%0d expected=%0d",r,c,raw,got,
                 $signed(corrected[r][64*c+:64]));
      end
      take=1; @(negedge clk); take=0;
    end
    $display("C25B_PV_TC_PASS rows=%0d G=%0d F=%0d first=%0d low_to_first=%0d total=%0d dot_panels=%0d",
             rows,g,f,switch_cycle-start_cycle,first_row_cycle-switch_cycle,cycle-start_cycle,2*n);
    $finish;
  end
  initial begin #60000; $fatal(1,"timeout"); end
endmodule
