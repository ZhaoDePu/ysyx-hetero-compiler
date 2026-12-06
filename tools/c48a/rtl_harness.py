"""Derive a component fixture from the signed P5-M1 whole-network bench."""
import argparse
from pathlib import Path


def adapt(src):
    # Preserve the existing clock, PS register accesses, DDR and fault checks.
    substitutions = {
        "reg [63:0] base_words[0:6];":
            """reg [63:0] base_words[0:6];
    reg [31:0] a8_words[0:2047];
    wire component=audit_case[0]>=100;
    wire [31:0] vocab_count=component ? audit_case[1] : 248320;""",
        'if(setup[9]) begin\n            $readmemh("logits.hex",gold_logits,0,setup[13]*248320-1);':
            'if(audit_case[0]>=100) $readmemh("a8.hex",a8_words,0,audit_case[2]-1);\n'
            '        if(setup[9]) begin\n            $readmemh("logits.hex",gold_logits,0,setup[13]*(audit_case[0]>=100 ? audit_case[1] : 248320)-1);',
        "        for(integer n=0;n<7;n=n+1) begin":
            """        if(component)
            for(integer n=0;n<audit_case[2];n=n+1)
                wr(BOND+40'h14000+40'(4*n),a8_words[n]);
        for(integer n=0;n<7;n=n+1) begin""",
        "checked_logits!=248320*setup[13]": "checked_logits!=vocab_count*setup[13]",
        "dut.tc_row_slot*248320": "dut.tc_row_slot*vocab_count",
    }
    for old,new in substitutions.items():
        if old not in src:
            raise ValueError("P5 bench source does not match signed fixture")
        src=src.replace(old,new)
    assert "parameter integer READ_BEATS" in src
    return src


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("original",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(adapt(a.original.read_text()),encoding="utf-8")
