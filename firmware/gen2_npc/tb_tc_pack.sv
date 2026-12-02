module tb_tc_pack;
  reg clk=0;
  always #5 clk=~clk;
  reg rst=1,cmd=0,valid=0,take=0;
  wire ready,out,panel_ready,error,slot;
  wire [3:0] row;
  wire [1535:0] result;
  wire [31:0] overflow;
  reg [4:0] m;
  reg fold;
  reg [5:0] format;
  reg [127:0] zero_points;
  reg [511:0] scale;
  reg [511:0] ap;
  reg [1023:0] b0,b1;
  reg [511:0] a_all[0:7];
  reg [1023:0] b0_all[0:7],b1_all[0:7];
  reg [2047:0] want[0:3];
  int file_id,wire_fmt,f,rows,g,e,n;
  reg [63:0] z;
  string dir;
  a12_tc_wave1 dut(clk,rst,cmd,ready,error,m,fold,2'd0,10'd32,10'd32,1'b0,1'b1,1'b1,
      format,zero_points,256'd0,4'ha,scale,2'd2,{16{16'd127}},8'sd14,
      valid,panel_ready,ap,b0,b1,out,take,slot,row,result,overflow);
  initial begin
    if(!$value$plusargs("vectors=%s",dir)) $fatal(1,"missing fixture");
    file_id=$fopen({dir,"/metadata.txt"},"r");
    if($fscanf(file_id,"%d %d %d %d %d %h",wire_fmt,f,rows,g,e,z)!=6) $fatal(1,"metadata");
    $fclose(file_id);
    m=5'(rows); fold=f==2;
    format={3'(wire_fmt),3'(wire_fmt)};
    zero_points={z,z}; scale={32{16'(e)}};
    n=g/(4*f);
    $readmemh({dir,"/a.hex"},a_all,0,n-1);
    $readmemh({dir,"/b0.hex"},b0_all,0,n-1);
    $readmemh({dir,"/b1.hex"},b1_all,0,n-1);
    $readmemh({dir,"/expected.hex"},want);
    repeat(3) @(negedge clk);
    rst=0; wait(ready); @(negedge clk); cmd=1; @(negedge clk); cmd=0;
    for(integer i=0;i<n;i=i+1) begin
      wait(panel_ready); @(negedge clk);
      ap=a_all[i]; b0=b0_all[i]; b1=b1_all[i]; valid=1;
      @(negedge clk); valid=0;
    end
    for(integer r=0;r<rows;r=r+1) begin
      #1;
      while(!out) begin @(negedge clk); #1; end
      if(error || overflow!=0 || row!=r) $fatal(1,"metadata at row %0d",r);
      for(integer col=0;col<32;col=col+1)
        if(result[48*col+:48]!==want[r][64*col+:48])
          $fatal(1,"fmt=%0d f=%0d r=%0d col=%0d got=%h want=%h",wire_fmt,f,r,col,result[48*col+:48],want[r][64*col+:48]);
      take=1;
      @(negedge clk); take=0;
    end
    $display("C25_TC_PACK_RTL_PASS wire=%0d F=%0d M=%0d",wire_fmt,f,rows);
    $finish;
  end
  initial begin #60000; $fatal(1,"timeout"); end
endmodule
