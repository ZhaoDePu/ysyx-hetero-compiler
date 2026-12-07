"""Generate the signed whole-tile KV-only fixtures from real companion operands."""
import argparse
import ctypes
from pathlib import Path

import numpy as np

from tools.c32.model import AuditedDense, Wave2
from tools.c48a.rtl_vectors import export, quant
from tools.c48b.repair_probe import update
from tools.c49.short_scan import write_at_position
from tools.c50.emit_repair import kv_only


def bind_bench(text):
    edits = (
        ("wire component=audit_case[0]==102;",
         'wire component=audit_case[0]==102 || $test$plusargs("companion");'),
        ("wr(BOND+40'(1792*64+4*n),embedding_fp[n]);",
         "wr(BOND+40'(768*64+4*n),embedding_fp[n]);"),
        ("if(audit_case[0]==102) begin", 'if(audit_case[0]==102 || $test$plusargs("companion")) begin'),
        ('if(!$test$plusargs("probe_only") && got!==gold_hidden[n])',
         'if(!$test$plusargs("companion") && !$test$plusargs("probe_only") && got!==gold_hidden[n])'),
        ('if(got!==tap_fp[i])', 'if(!$test$plusargs("companion") && got!==tap_fp[i])'),
        ("rd(CTL+8,got); if(got!=32'hdcbf) $fatal(1,\"P6A CAP mismatch\");",
         """rd(CTL+8,got); if(got!=32'hdcbf) $fatal(1,"P6A CAP mismatch");
        rd(CTL+12,got); if(got!=32'h1d307077) $fatal(1,"P6A BUILD mismatch");"""),
    )
    # Shared QuantPack can initialize and then update a scale row. Check the
    # final assembled SRAM bytes at PREP retirement, before a later macro reuses them.
    start = text.index("    always @(posedge tile_clk) begin")
    end = text.index("    localparam", start)
    monitor = r"""
    always @(posedge tile_clk)
        if(tile_resetn && dut.run_active && dut.saved_cmd[15:0]==16'h0104 &&
           dut.b_req_valid[4] && dut.b_req_ready[4] && dut.b_req_write[4])
            $fatal(1,"KV-only wrote to Bond activation storage");
    reg [511:0] prep_observed[0:65];
    integer row;
    always @(posedge tile_clk) begin
        if(tile_resetn && dut.vop.operation==5 && dut.b_req_valid[3] &&
           dut.b_req_ready[3] && dut.b_req_write[3]) begin
            row=int'(dut.b_req_block[3])-1280;
            if(row<0 || row>=audit_case[2]/16) $fatal(1,"MTP_PREP output row %0d",row);
            for(integer b=0;b<64;b=b+1)
                if(dut.b_req_strb[3][b])
                    prep_observed[row][8*b+:8]<=dut.b_req_wdata[3][8*b+:8];
        end
        if(tile_resetn && dut.complete && dut.saved_cmd[15:0]==16'h0503) begin
            for(integer i=0;i<audit_case[2]/16;i=i+1)
                if(prep_observed[i]!==prep_gold[i]) $fatal(1,"MTP_PREP retired row %0d",i);
            prep_checked<=int'(audit_case[2]/16);
        end
    end

"""
    text=text[:start]+monitor+text[end:]
    # Bind the same elaboration identity as the signoff bitstream.
    edits += ((".CAPABILITIES(16'hdcbf))", ".CAPABILITIES(16'hdcbf), .BUILD_HASH(32'h1d307077))"),)
    for before, after in edits:
        if text.count(before) != 1:
            raise ValueError(f"Unexpected signed testbench: {before}")
        text = text.replace(before, after)
    return text


def make(a):
    h = np.fromfile(a.vectors/"pos-1.hidden.f32","<f4")
    m = Wave2(AuditedDense(a.source,a.weights,a.lib/"native.so"),a.lib/"wave.so")
    token = 198
    emb = m.w.embed(token)
    q = quant(np.concatenate((m.norm("mtp.pre_fc_norm_embedding",emb),
                              m.norm("mtp.pre_fc_norm_hidden",h))),
              ctypes.CDLL(str(a.lib/"gen3.so")))
    assert kv_only((a.images/"repair.g3mc.bin").read_bytes()) == (a.images/"repair-kv-only.g3mc.bin").read_bytes()
    if a.short_control:
        pos=2047
        rec,_=update(m,token,h,pos)
        old=(a.vectors/"pos-1.kv8").read_bytes()
        write_at_position(a,"short",pos,1,emb,h,q,old,rec)
        (a.out/"short"/"repair-pos2047"/"audit.hex").write_text(f"00000003\n00000000\n{len(q)//4:08x}\n")
        return
    for pos in (0,318,1138,2047):
        rec, _ = update(m,token,h,pos)
        # The active bank is intentionally unmapped. The ABI still receives K=history+1.
        write_at_position(a,"native",pos,max(0,pos-1),emb,h,q,b"",rec)
        fixture = a.out/"native"/f"repair-pos{pos}"
        raw = fixture/"program.g3mc.bin"
        image = kv_only(raw.read_bytes())
        raw.write_bytes(image)
        export(fixture/"tcm.hex",image.ljust(0x3280,b"\0")+a.tcm.read_bytes()[0x3280:])
        (fixture/"audit.hex").write_text(f"00000004\n00004000\n{len(q)//4:08x}\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source","weights","lib","vectors","images","out","tcm"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--high",action="store_true")
    p.add_argument("--short-control",action="store_true")
    a=p.parse_args()
    make(a)
