"""Full Layer 0 DeltaNet recurrence, shadow state and O/FFN closure."""
import argparse
import ctypes as ct
from pathlib import Path
import struct

import numpy as np

from firmware.gen2_npc.build import tma
from tools.c31.layers import ROOT, macro
from tools.c33.quant_case import DDR, fixture, vc_descriptor
from tools.c34.execution import RESULT
from tools.c34.layers import AttentionLayer, LIVE, data, fp
from tools.c34 import delta_micro
from tools.vc_asm import assemble

ROW = 512
HEAD_ST = 65536
DN = 0x100000
FULL_SCORE = 2048*64
CONV = ROOT/"tools/c26/q35_vc.vcs"


class DeltaLayer(AttentionLayer):
    aperture = 0x4000000
    def __init__(self, table, weights, captured, native, wave, *, layer=0):
        delta = dict(
            conv=assemble(macro(CONV,"q35_conv_silu",True))[0],
            gates=assemble(macro(CONV,"q35_alpha_beta"))[0],
            select=delta_micro.select_gain(),
            l2=delta_micro.l2_or_gated(False),
            dn=delta_micro.recurrence(),
            gather=delta_micro.gather(),
            gate_norm=delta_micro.l2_or_gated(True),
        )
        super().__init__(table, weights, captured, native, layer=layer, procedures=delta)
        self.fx = ct.CDLL(str(wave))

    def gather_read(self, queue, ext, loc, span, rows, external_stride, local_stride,
                    planes=1, external_plane=0, local_plane=0):
        """Bounded TMA broadcast rectangles. Repeated sources are read-only."""
        numbers = (ext, loc, span, external_stride, local_stride, external_plane, local_plane)
        if (any(n<0 or n%64 for n in numbers)
                or not 1 <= rows <= 4096 or not 1 <= planes <= 4096
                or not 0 < span <= 65536 or rows>1 and local_stride<span
                or planes>1 and local_plane < (rows-1)*local_stride+span
                or loc < 16384 or loc+(planes-1)*local_plane+(rows-1)*local_stride+span > 0x200000
                or ext+(planes-1)*external_plane+(rows-1)*external_stride+span > self.aperture
                or external_stride >= 1<<24 or external_plane >= 1<<24
                or local_stride >= 1<<22 or local_plane >= 1<<22 or queue not in (0,1)):
            raise ValueError("invalid read-only broadcast rectangle")
        d=tma(DDR+ext,0,loc,span//64)
        d|=(rows-1)<<114 | (planes-1)<<126 | external_stride<<138 | external_plane<<162
        d|=local_stride<<186 | local_plane<<208
        self.g.issue(queue,d)

    def convolve(self, projected):
        history = fp(self.x["conv"].T[:3])
        weights = fp(self.x["conv_weight"].T)
        channel_first = data(self.x["conv"].T[1:])
        state_tail = self.g.output(channel_first)
        # Derive exact, unnormalized Conv+SiLU vectors from the frozen C99 Wave2 math.
        conv = np.empty(6144,"<f4")
        fn=self.fx.c32_conv
        fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_uint,ct.c_void_p]
        fn.restype=None
        ca=fp(self.x["conv"])
        cw=fp(self.x["conv_weight"])
        fn(ca.ctypes.data,cw.ctypes.data,6144,conv.ctypes.data)
        result=self.g.output(data(conv))
        for first in (0,3072):
            n=12288
            loc=LIVE
            for i in range(3):
                if hasattr(self, "conv_source"):
                    self.g.tma(i%2,self.conv_source+i*24576+first*4,loc+i*16384,n)
                else:
                    self.load(i%2,data(history[i,first:first+3072]),loc+i*16384)
            self.g.tma(1,projected+first*4,loc+3*16384,n)
            for i in range(4):
                self.load(i%2,data(weights[i,first:first+3072]),loc+(4+i)*16384)
            self.g.sync(3)
            self.g.vc(self.pc["conv"],192,loc,8)
            self.g.sync(16)
            self.g.tma(2,result+first*4,loc+8*16384,n)
            for plane in range(3):
                self.g.tma(2,state_tail+plane*24576+first*4,loc+(plane+1)*16384,n)
            self.g.sync(4)
        return result,state_tail

    def normalize_head_block(self, source, expected, q):
        self.g.tma(0,source,LIVE,8192)
        self.load(1,struct.pack("<f",1e-6).ljust(64,b"\0"),LIVE+16384)
        self.load(1,struct.pack("<f",1/np.sqrt(128.) if q else 1.).ljust(64,b"\0"),LIVE+24576)
        self.g.sync(3)
        self.g.vc(self.pc["l2"],16,LIVE,7,3)
        self.g.sync(16)
        result=self.g.output(data(expected))
        self.g.tma(2,result,LIVE+8192,8192)
        self.g.sync(4)
        return result

    def gates(self,a,b):
        self.g.tma(0,a,LIVE,64)
        self.load(0,data(self.x["gate_bias"]),LIVE+64)
        self.load(1,data(self.x["neg_a"]),LIVE+128)
        self.g.tma(1,b,LIVE+192,64)
        self.g.sync(3)
        self.g.vc(self.pc["gates"],1,LIVE,0)
        self.g.sync(16)
        scalars=b"".join(data(self.x[k][h:h+1]).ljust(64,b"\0")
                         for h in range(16) for k in ("alpha","beta"))
        base=self.g.output(scalars)
        for i in range(16):
            descriptor=vc_descriptor(self.pc["select"],1,LIVE+256,0)
            descriptor=(descriptor&~(0xffff<<18)) | 1<<(18+i)
            self.g.issue(4,descriptor)
            self.g.sync(16)
            self.g.tma(2,base+128*i,LIVE+384,128)
            self.g.sync(4)
        return base

    def state_update(self, gains, values, normalized_k, normalized_q):
        prior=self.state_source if hasattr(self, "state_source") else self.g.external(data(self.x["state_before"]))
        state=self.g.output(data(self.x["state_after"]))
        scores=self.x["dn"].reshape(-1)
        sparse=self.g.output(b"".join(data(scores[i:i+1]).ljust(64,b"\0") for i in range(len(scores))))
        masks=self.g.external(b"".join(struct.pack("<I",1<<i).ljust(64,b"\0") for i in range(16)))
        self.gather_read(0,masks,DN+8*HEAD_ST,64,16,64,ROW,8,0,16*ROW)
        self.g.sync(1)
        for head in range(16):
            for lane in (0,1):
                self.gather_read(lane,gains+head*128+lane*64,DN+lane*HEAD_ST,64,128,0,ROW)
            self.gather_read(0,values+head*ROW,DN+2*HEAD_ST,64,16,0,ROW,8,64,16*ROW)
            self.gather_read(0,normalized_k+head*ROW,DN+3*HEAD_ST,ROW,128,0,ROW)
            self.gather_read(1,normalized_q+head*ROW,DN+4*HEAD_ST,ROW,128,0,ROW)
            self.g.tma(1,prior+head*HEAD_ST,DN+7*HEAD_ST,HEAD_ST)
            self.g.sync(3)
            self.g.vc(self.pc["dn"],128,DN,10,3)
            self.g.sync(16)
            self.g.tma(2,state+head*HEAD_ST,DN+6*HEAD_ST,HEAD_ST)
            self.g.tma(2,sparse+head*8192,DN+5*HEAD_ST,64,128,64,ROW)
            self.g.sync(4)
        for i in (0,65536):
            self.g.tma(i//65536,sparse+i,DN+i,65536)
        selector=b"".join(struct.pack("<16I",*(0 if j==i else 1 for j in range(16)))
                          for i in range(16))
        from_ddr=self.g.external(selector)
        self.gather_read(1,from_ddr,DN+FULL_SCORE,1024,128,0,1024)
        self.g.sync(3)
        self.g.vc(self.pc["gather"],128,DN,11,4)
        self.g.sync(16)
        dense=self.g.output(data(scores))
        self.g.tma(2,dense,DN+2*FULL_SCORE,64,128,64,1024)
        self.g.sync(4)
        return dense,state

    def gated_norm(self, score, z):
        size=8192
        self.g.tma(0,score,LIVE,size)
        self.load(0,struct.pack("<f",1e-6).ljust(64,b"\0"),LIVE+2*size)
        gamma=self.g.external(data(self.x["dn_gamma"]))
        self.gather_read(1,gamma,LIVE+4*size,512,16,0,512)
        self.g.tma(1,z,LIVE+5*size,size)
        self.g.sync(3)
        self.g.vc(self.pc["gate_norm"],16,LIVE,7,3)
        self.g.sync(16)
        return self.g.quant(fp(self.x["o_input"]),LIVE+size,self.pc["quant"])

    def run_layer(self, initial=None):
        x=self.x
        if initial is None:
            initial=self.g.external(data(x["layer_input"]))
        n=x["normalized"]
        with self.model.open("rb") as weights:
            act=self.norm_quant(initial,x["input_gamma"],n)
            pa=self.projection(weights,0,"linear_attn.in_proj_a",n,act)
            pb=self.projection(weights,1,"linear_attn.in_proj_b",n,act)
            qkv=self.projection(weights,2,"linear_attn.in_proj_qkv",n,act)
            z=self.projection(weights,3,"linear_attn.in_proj_z",n,act)
            gains=self.gates(pa,pb)
            con,hs=self.convolve(qkv)
            q=self.normalize_head_block(con,x["query"],True)
            k=self.normalize_head_block(con+8192,x["key"],False)
            score,ds=self.state_update(gains,con+16384,k,q)
            oa=self.gated_norm(score,z)
            o=self.projection(weights,4,"linear_attn.out_proj",x["o_input"],oa)
            resid=self.residual(initial,o,x["post_attention"])
            final=self.ffn(weights,resid)
        return final,hs,ds

    def build(self, obj, out):
        final,hs,ds=self.run_layer()
        g=self.g
        fixture(out,g.image(obj),self.code,bytes(g.init),bytes(g.gold),g.counts,
                output_offset=RESULT,mailbox=bytes(g.mail),scope="complete Layer 0, real second-token DeltaNet",
                ctx=2,c31l_layer=0,final_ddr=final,final_bytes=4096,
                conv_state_ddr=hs,conv_state_bytes=73728,conv_state_layout="three time-major FP32 planes",
                dn_state_ddr=ds,dn_state_bytes=1048576,dn_state_layout="head, output row, input dimension",
                projection_stages=g.stages,compact_records=len(g.records))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("table","weights","captured","native","wave","obj","out"):
        p.add_argument(n,type=Path)
    a=p.parse_args()
    DeltaLayer(a.table,a.weights,a.captured,a.native,a.wave).build(a.obj,a.out)


if __name__ == "__main__":
    main()
