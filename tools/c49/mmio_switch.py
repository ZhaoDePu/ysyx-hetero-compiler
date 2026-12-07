"""Add a no-reset, warm-context switch to the signed P5-M2 MMIO fixture."""
import sys
from pathlib import Path


SEQUENCE = r"""
    task automatic accept_run(input [15:0] e,input [3:0] slots,
                              input [31:0] token0,input [31:0] token1);
        while(!run_valid) @(negedge clk);
        @(negedge clk); run_ready=1;
        @(negedge clk); run_ready=0;
        result_valid_slots=slots==1?1:3;
        result_slots[31:0]=token0;
        result_slots[159:128]=token1;
        complete(e,slots,0,0);
        rd(16'h0018,0,0);
    endtask

    task automatic warm_switch;
        rd(16'h000c,32'h821f0f6b,0);
        host_wr(16'h0058,32'h50000000,0);
        host_wr(16'h005c,32'd8,0);
        host_wr(16'h0060,32'h5a000000,0);
        host_wr(16'h0064,32'd8,0);
        host_wr(16'h0068,32'h54000000,0);
        host_wr(16'h006c,32'd8,0);
        host_wr(16'h0070,32'h56000000,0);
        host_wr(16'h0074,32'd8,0);
        host_wr(16'h0028,32'ha,0);

        setup_prefix(1,1138);
        host_wr(16'h0010,1,0);
        descriptor(0,0);
        accept_run(1,2,198,760);
        rd(16'h0270,32'h303,0);
        host_wr(16'h0278,1,0);
        host_wr(16'h027c,32'h80000001,0);
        rd(16'h0110,198,0);
        rd(16'h0280,1139,0);
        rd(16'h0058,32'h58000000,0);
        rd(16'h0068,32'h56000000,0);

        host_wr(16'h001c,32'h01110002,0);
        host_wr(16'h0020,1139,0);
        host_wr(16'h0024,1139,0);
        host_wr(16'h0028,32'h5,0);
        host_wr(16'h0010,1,0);
        if(pfx_snapshot || pfx_req_valid) $fatal(1,"M1 inherited PFX state");
        accept_run(2,1,760,0);
        host_wr(16'h0010,8,0);
        rd(16'h0110,760,0);
        rd(16'h0058,32'h50000000,0);
        rd(16'h0068,32'h54000000,0);
        rd(16'h0028,32'ha,0);

        setup_prefix(2,1140);
        host_wr(16'h001c,32'h03220003,0);
        host_wr(16'h0010,1,0);
        descriptor(0,0);
        accept_run(3,2,2614,369);
        rd(16'h0270,32'h303,0);
        host_wr(16'h0278,1,0);
        host_wr(16'h027c,32'h80000002,2);
        rd(16'h0058,32'h50000000,0);
        host_wr(16'h0278,2,0);
        host_wr(16'h027c,32'h80000002,0);
        rd(16'h0110,2614,0);
        rd(16'h0120,369,0);
        rd(16'h0280,1142,0);
        rd(16'h0058,32'h5a000000,0);
        rd(16'h0068,32'h56000000,0);
        repeat(2) @(negedge clk);
        if(committed!=3) $fatal(1,"unexpected number of publishes %0d",committed);
        $display("PASS signed MMIO M2 -> M1 -> M2 without reset at pos 1138 / 1139 / 1140, stale cookie refused");
        $finish;
    endtask
"""

if __name__ == "__main__":
    original = Path(sys.argv[1]).read_text()
    marker = "    task automatic prefix_regression;"
    assert original.count(marker) == 1
    result = original.replace(marker, SEQUENCE + marker)
    result = result.replace("32'hce036e4e", "32'h821f0f6b")
    result = result.replace("        prefix_regression();", "        warm_switch();")
    Path(sys.argv[2]).write_text(result)
