`timescale 1ns/1ps
module tb_c29_gen21_scale;
  reg clk=0; always #2.5 clk=~clk;
  reg rst=1,valid=0,pow2=0;
  reg signed [22:0] dot=0;
  reg signed [15:0] mant=0;
  reg signed [10:0] distance=0;
  reg signed [47:0] acc=0;
  wire result_valid,overflow;
  wire signed [47:0] result;
  a12_tc_scale_mac dut(clk,rst,valid,dot,mant,distance,pow2,acc,result_valid,result,overflow);
  integer fd,n,k,ai,mi,di,pi,sticky,eo;
  reg signed [63:0] prior,want;
  string path;
  initial begin
    if(!$value$plusargs("vectors=%s",path)) $fatal(1,"no vectors");
    fd=$fopen(path,"r");
    repeat(4) @(negedge clk);
    rst=0;k=0;
    n=$fscanf(fd,"%d %d %d %d %d %d %d %d",prior,ai,mi,di,pi,sticky,want,eo);
    while(n==8) begin
      acc=prior[47:0];dot=23'(ai);mant=16'(mi);distance=11'(di);pow2=pi!=0;valid=1;
      @(negedge clk);valid=0;
      wait(result_valid); @(negedge clk);
      if(result!==want[47:0] || (overflow|sticky[0])!==eo[0])
        $fatal(1,"scale vector=%0d got=%0d expected=%0d overflow=%0d sticky=%0d",k,result,want,overflow,eo);
      k=k+1;
      n=$fscanf(fd,"%d %d %d %d %d %d %d %d",prior,ai,mi,di,pi,sticky,want,eo);
    end
    $fclose(fd);
    if(k!=2057) $fatal(1,"truncated gold");
    $display("C29_GEN21_FROZEN_SCALE_PASS vectors=%0d",k);
    $finish;
  end
  initial begin #1000000; $fatal(1,"timeout"); end
endmodule
