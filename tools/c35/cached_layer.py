"""Replay full Layer 3 with native history and chronological Wave2 attention."""
import argparse
from pathlib import Path
import struct

import numpy as np

from tools.c30.schedule import transfer
from tools.c33.ffn_graph import LIVE
from tools.c33.quant_case import DDR, fixture
from tools.c34.layers import AttentionLayer, KVA, ROTA, data, fp
from tools.c34.execution import RESULT
from tools.c34 import kv_program, micro
from tools.c31.layers import macro
from tools.c35 import history, online
from tools.c35.records import ReplayGraph
from tools.vc_asm import assemble

HEAD = 1024


class CachedLayer(AttentionLayer):
    def __init__(self, table, weights, capture, library, native, *, layer=3):
        procedures = {
            "rope": assemble(macro(ROTA, "rope", True))[0],
            "kv": kv_program.program(),
            "metadata": micro.metadata(),
        } | history.microcode() | online.microcode()
        super().__init__(table, weights, capture, library, layer=layer, procedures=procedures)
        self.g = ReplayGraph(self.g.raw)
        self.past = native.read_bytes()[:-history.RECORD]
        self.ctx = len(self.past)//history.RECORD+1
        if (self.ctx != int(self.x["position"])+1 or
                (self.past and not np.array_equal(history.decode(self.past), self.x["prior_kv"].reshape(-1,4,256)))):
            raise ValueError("native history differs from recorded Wave2 position")

    def gqa(self, query, qgate, kv_views):
        g = self.g
        if self.past:
            if hasattr(self, "decoded_history"):
                past = self.decoded_history
            else:
                source = self.history_source if hasattr(self,"history_source") else g.external(self.past)
                past = [history.unpack_head(g, self.pc, source, self.past, h) for h in range(4)]
        reset = bytearray(5*HEAD)
        struct.pack_into("<I", reset, 3*HEAD, 0xff800000)
        reset_addr = g.external(reset)
        mix = g.output(data(self.x["pv"]))
        gated = g.output(data(self.x["o_input"]))
        update = g.vc_word(self.pc["update"], 16, KVA, 4)
        for h in range(8):
            kvh = h//4
            g.tma(0, reset_addr, KVA+3*HEAD, 5*HEAD)
            g.sync(1)
            g.tma(0, query+h*HEAD, KVA, HEAD)
            g.tma(1, qgate+2*h*HEAD+HEAD, KVA+4*HEAD, HEAD)
            g.sync(3)
            if self.past:
                first = transfer("chronological K",0,DDR+past[kvh],KVA+HEAD,HEAD).descriptor
                second = transfer("chronological V",1,DDR+past[2+kvh],KVA+2*HEAD,HEAD).descriptor
                g.stepped(self.ctx-1, HEAD, first, second, 4, update)
            g.tma(0, kv_views[kvh], KVA+HEAD, HEAD)
            g.tma(1, kv_views[2+kvh], KVA+2*HEAD, HEAD)
            g.sync(3)
            g.issue(4, update)
            g.sync(16)
            g.vc(self.pc["finish"], 16, KVA, 4)
            g.sync(16)
            g.tma(2, mix+h*HEAD, KVA+5*HEAD, HEAD)
            g.tma(2, gated+h*HEAD, KVA+3*HEAD, HEAD)
            g.sync(4)
        return gated

    def run_layer(self, initial=None):
        x, g = self.x, self.g
        if initial is None:
            initial = g.external(data(x["layer_input"]))
        theta = self.theta_source if hasattr(self,"theta_source") else g.external(data(x["theta"]))
        n = x["normalized"]
        with self.model.open("rb") as weights:
            act = self.norm_quant(initial, x["input_gamma"], n)
            q,k,v = (self.projection(weights, i, "self_attn."+label+"_proj", n, act)
                     for i, label in enumerate("qkv"))
            rq,rk = self.rotary(q, True, theta),self.rotary(k, False, theta)
            cache,views = self.append_kv(rk,v)
            attn = self.gqa(rq,q,views)
            g.tma(0,attn,LIVE,8192)
            g.sync(1)
            oa = g.quant(fp(x["o_input"]),LIVE,self.pc["quant"])
            o = self.projection(weights,3,"self_attn.o_proj",x["o_input"],oa)
            resid = self.residual(initial,o,x["post_attention"])
            final = self.ffn(weights,resid)
        return final, cache

    def build(self, obj, out):
        final, cache = self.run_layer()
        g = self.g
        fixture(out, g.image(obj), self.code, bytes(g.init), bytes(g.gold), g.counts,
                output_offset=RESULT, mailbox=bytes(g.mail), ctx=self.ctx, c31l_layer=3,
                final_ddr=final, final_bytes=4096, kv_ddr=cache, kv_bytes=history.RECORD,
                kv_prior_input_format="native packed int8 K0/K1/V0/V1 + four FP32 scales",
                scope="complete Layer 3 with native history and chronological VC GQA",
                projection_stages=g.stages)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("table","weights","capture","library","native","obj","out"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    CachedLayer(a.table,a.weights,a.capture,a.library,a.native).build(a.obj,a.out)


if __name__=="__main__":
    main()
