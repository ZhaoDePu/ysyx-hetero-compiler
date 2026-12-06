"""Emit true-activation TAP and PREP component vectors for P5-M2."""
import argparse
import ctypes
from pathlib import Path

import numpy as np

from tools.c43.abi import Descriptor, NULL, WIRE
from tools.c44.aux_dir import ENTRY
from tools.c48a.rtl_vectors import quant


def hex_rows(path, data, block=64):
    if len(data)%block:
        raise ValueError("unaligned vector")
    path.write_text("".join(data[i:i+block][::-1].hex()+"\n" for i in range(0,len(data),block)))


def build(activation, directory, wave_so, gen3_so, out):
    inputs=[np.fromfile(activation/f"pos-1.{key}.f32","<f4")
            for key in ("embedding","hidden")]
    h = len(inputs[0])
    if inputs[1].size!=h or h not in (1024,2048):
        raise ValueError("model geometry")
    aux=directory.read_bytes()
    row=aux[64+24*64:64+25*64]
    offsets=ENTRY.unpack(row)
    wave=ctypes.CDLL(str(wave_so))
    wave.c32_norm.argtypes=[ctypes.c_void_p]*2+[ctypes.c_uint]*4+[ctypes.c_void_p]
    wave.c32_norm.restype=None

    def norm(v,i):
        gamma=np.frombuffer(aux,"<f4",offset=offsets[i],count=h)
        result=np.empty_like(v)
        wave.c32_norm(v.ctypes.data,gamma.ctypes.data,1,h,0,0x3f800000,result.ctypes.data)
        return result

    quantizer=ctypes.CDLL(str(gen3_so))
    for mode in ("prep","tap"):
        p=out/mode
        p.mkdir(parents=True)
        prep=mode=="prep"
        src0,src1,dst=(768,1536,1280) if prep else (256,0,1536)
        cmd=Descriptor(3,5 if prep else 6,255,0,1,0,0,0,0,h,2*h if prep else 0,
                       NULL,NULL,src0,src1,dst,24)
        hex_rows(p/"job.hex",WIRE.pack(*cmd.words()).ljust(64,b"\0")+aux[:64]+row)
        hex_rows(p/"ddr-aux.hex",aux)
        data=bytearray(64*16384)
        data[src0*64:src0*64+4*h]=inputs[0 if prep else 1].tobytes()
        if prep:
            data[src1*64:src1*64+4*h]=inputs[1].tobytes()
        hex_rows(p/"bond-in.hex",data[:64*max(src0+h//16,src1+h//16)])
        val=quant(np.concatenate((norm(inputs[0],3),norm(inputs[1],4))),quantizer) if prep \
            else norm(inputs[1],1).tobytes()
        data=bytes(dst*64)+val
        hex_rows(p/"bond-out.hex",data)
        checked=len(val)//64
        (p/"expected-index.hex").write_text(f"{checked:x}\n"+
               "".join(f"{i:x}\n" for i in range(dst,dst+checked)))


def instrument(fixture):
    source = fixture.read_text()
    old = "z15_gen3_wave4_vop dut("
    marker = "    integer expected_count=0;"
    timeout = 'if(done_valid!==1\'b1) $fatal(1,"timeout state=%0d",dut.state);'
    if any(source.count(s)!=1 for s in (old,marker,timeout)):
        raise ValueError("unexpected component fixture")
    source = source.replace(old,"z15_gen3_wave4_vop #(.ENABLE_MTP(1)) dut(")
    source = source.replace(marker, """    integer lost_prep_beats=0;
    always @(posedge clk)
      if (!rst && dut.prep && dut.n_valid && dut.n_out_ready && !dut.quant_in_ready)
        lost_prep_beats<=lost_prep_beats+1;
"""+marker)
    source = source.replace("cycle_count<40000","cycle_count<12000")
    source = source.replace("case/aux.hex","case/ddr-aux.hex")
    return source.replace(timeout,
        'if(done_valid!==1\'b1) $fatal(1,"timeout state=%0d lost_prep_beats=%0d",dut.state,lost_prep_beats);')


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("activation","directory","wave","gen3","out"):
        p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args()
    build(a.activation,a.directory,a.wave,a.gen3,a.out)
