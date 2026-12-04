"""Real frozen-RTL end-to-end Gen2.1 layer schedules."""
import argparse
import ctypes as ct
from pathlib import Path
import struct

import numpy as np

from tools.c31.layers import ROOT, macro
from tools.c32.cast import program as cast
from tools.c33.ffn_graph import layer_matrices, LIVE
from tools.c33.quant import program as g64
from tools.c33.quant_case import fixture
from tools.c34 import kv, kv_program, micro
from tools.c34.execution import LayerGraph, RESULT
from tools.vc_asm import assemble

B = 64
ROTA = ROOT/"firmware/gen2_npc/vc_wave2b.vcs"
NORM = ROOT/"tools/c31/rms.vcs"
KVA = 0x180000


def fp(x):
    return np.ascontiguousarray(x, "<f4")


def data(x):
    return fp(x).tobytes()


def asm(name, lines):
    return assemble("@"+name+"\n"+"\n".join(lines)+"\nEND")[0]


class AttentionLayer:
    def __init__(self, table, model, captured, proj_lib, *, layer=3, procedures=None):
        self.x = np.load(captured)
        self.rows = layer_matrices(table.read_bytes(), layer)
        self.mlp_index = len(self.rows)-3
        self.model = model
        self.host = ct.CDLL(str(proj_lib))
        fn = self.host.c32_native_w4_raw
        fn.argtypes = [ct.c_void_p, ct.c_uint, ct.c_uint, ct.c_uint, ct.c_void_p, ct.c_void_p]
        fn.restype = None
        self.g = LayerGraph(fn)
        self.prefix = f"weight:model.language_model.layers.{layer}."
        residual = asm("add_residual", ("LOOP work", "LOAD v0 0", "LOAD v1 1",
                                       "EXEC v2 v0 v1 s0 0 0 0", "STORE v2 2", "AGAIN"))
        self.pc = {}
        self.code = b""
        entries = {
            "norm": assemble(NORM.read_text())[0], "quant": g64(), "cast": cast("fast")[0],
            "swiglu": assemble(macro(ROTA, "swiglu", True))[0], "residual": residual,
        }
        if procedures is None:
            procedures = {
                "rope": assemble(macro(ROTA, "rope", True))[0], "kv": kv_program.program(),
                "attention": micro.attention(), "metadata": micro.metadata(),
            }
        for k, v in (entries | procedures).items():
            self.pc[k] = len(self.code)//4
            self.code += v
        if len(self.code)>2048:
            raise ValueError(f"VC needs {len(self.code)} B (budget 2048)")

    def load(self, q, what, loc):
        return self.g.tma(q,self.g.external(what),loc,len(what))

    def norm_constants(self, gamma, width, local):
        size = width*4
        self.load(0,data(gamma),local+size)
        self.load(1,struct.pack("<f",1e-6).ljust(B,b"\0"),local+3*size)
        self.load(1,struct.pack("<f",1/width).ljust(B,b"\0"),local+4*size)

    def norm_quant(self, source, gamma, normed):
        width=len(normed)
        self.g.tma(0,source,LIVE,width*4)
        self.norm_constants(gamma,width,LIVE)
        self.g.sync(3)
        self.g.vc(self.pc["norm"],width//16,LIVE,(width//16).bit_length()-1)
        self.g.sync(16)
        return self.g.quant(fp(normed),LIVE+width*8,self.pc["quant"])

    def projection(self, image, i, key, input_value, a):
        row = self.rows[i]
        width = row[2]
        if width == 16:
            row = (*row[:2],32,*row[3:])
        got,out = self.g.project(key,image,row,fp(input_value),a,self.pc["cast"])
        if data(out[:width]) != data(self.x[self.prefix+key]):
            raise ValueError(f"independent Wave2 projection mismatch: {key}")
        return got

    def residual(self, original, addend, expected):
        self.g.tma(0,original,LIVE,4096)
        self.g.tma(1,addend,LIVE+4096,4096)
        self.g.sync(3)
        self.g.vc(self.pc["residual"],64,LIVE,6)
        self.g.sync(16)
        at=self.g.output(data(expected))
        self.g.tma(2,at,LIVE+8192,4096)
        self.g.sync(4)
        return at

    def rotary(self, source, is_query, theta):
        tag = "q" if is_query else "k"
        values = self.x["rope_"+tag]
        self.norm_constants(self.x[tag+"_gamma"],256,LIVE)
        dst = self.g.output(data(values))
        for head in range(len(values)):
            self.g.tma(0,source+head*(2048 if is_query else 1024),LIVE,1024)
            self.g.sync(3)
            self.g.vc(self.pc["norm"],16,LIVE,4)
            self.g.sync(16)
            norm = LIVE+2048
            self.g.tma(2,dst+1024*head+256,norm+256,768)
            self.g.sync(4)
            # Rotation covers 64 channels. Its scratch overlaps the
            # already exported, unrotated suffix of this head.
            self.g.tma(0,theta,norm+256,128)
            self.g.sync(1)
            self.g.vc(self.pc["rope"],2,norm,1)
            self.g.sync(16)
            self.g.tma(2,dst+1024*head,norm+384,256)
            self.g.sync(4)
        return dst

    def append_kv(self, k, v):
        keys = self.x["rope_k"]
        vals = self.x[self.prefix+"self_attn.v_proj"].reshape(2,256)
        pairs = np.concatenate((keys,vals))
        codes, decoded = kv.encode(pairs)
        expected = np.concatenate((self.x["key"],self.x["value"]))
        if not np.array_equal(decoded, expected):
            raise ValueError("quantized snapshot differs from Wave2 KV8")
        # The reference preserves the sign of zero in its floating view.
        decoded = expected
        cache = self.g.output(codes)
        self.load(1,kv_program.constants(),KVA+3*1024)
        scales = []
        views = []
        for head in range(4):
            self.g.tma(0,(k if head<2 else v)+(head%2)*1024,KVA,1024)
            self.g.sync(3)
            self.g.vc(self.pc["kv"],1,KVA,4,2)
            self.g.sync(16)
            # Four compact lines spaced 4 vector rows apart.
            self.g.tma(2,cache+head*256,KVA+15*1024,64,4,64,256)
            scale=self.g.output(codes[1024+4*head:1028+4*head].ljust(64,b"\0"))
            self.g.tma(2,scale,KVA+2*1024,64)
            at=self.g.output(data(decoded[head]))
            self.g.tma(2,at,KVA+1024,1024)
            self.g.sync(4)
            scales.append(scale)
            views.append(at)
        # Pack four scalar FP32 scales into the cache's one metadata line.
        selectors=b"".join(struct.pack("<16I",*(0 if i==j else 1 for i in range(16)))
                           for j in range(4))
        self.load(1,selectors,KVA+256)
        for i,source in enumerate(scales):
            self.g.tma(0,source,KVA+i*64,64)
        self.g.sync(3)
        self.g.vc(self.pc["metadata"],1,KVA,0)
        self.g.sync(16)
        self.g.tma(2,cache+1024,KVA+8*64,64)
        self.g.sync(4)
        return cache,views

    def gqa(self, query, qgate, kv_views):
        if self.x["prior_kv"].shape != (1,2,2,256):
            raise ValueError("expected one already committed cached token")
        prior = fp(self.x["prior_kv"])
        mix = self.g.output(data(self.x["pv"]))
        gated = self.g.output(data(self.x["o_input"]))
        for kh in range(2):
            self.load(0,data(prior[0,0,kh]),KVA+1024)
            self.load(0,data(prior[0,1,kh]),KVA+3072)
            self.g.tma(1,kv_views[kh],KVA+2048,1024)
            self.g.tma(1,kv_views[2+kh],KVA+4096,1024)
            self.g.sync(3)
            for head in range(4*kh,4*kh+4):
                self.g.tma(0,query+head*1024,KVA,1024)
                self.g.tma(1,qgate+head*2048+1024,KVA+5120,1024)
                self.g.sync(3)
                self.g.vc(self.pc["attention"],16,KVA,4)
                self.g.sync(16)
                self.g.tma(2,mix+head*1024,KVA+7168,1024)
                self.g.tma(2,gated+head*1024,KVA+6144,1024)
                self.g.sync(4)
        return gated

    def ffn(self, weights, resid):
        norm = self.x["ffn_normalized"]
        qa = self.norm_quant(resid,self.x["post_attn_gamma"],norm)
        gate = self.projection(weights,self.mlp_index,"mlp.gate_proj",norm,qa)
        up = self.projection(weights,self.mlp_index+1,"mlp.up_proj",norm,qa)
        self.g.tma(0,gate,LIVE,14336)
        self.g.tma(1,up,LIVE+16384,14336)
        self.g.sync(3)
        self.g.vc(self.pc["swiglu"],224,LIVE,8)
        self.g.sync(16)
        act=self.x["swiglu_product"]
        da=self.g.quant(fp(act),LIVE+32768,self.pc["quant"])
        down=self.projection(weights,self.mlp_index+2,"mlp.down_proj",act,da)
        return self.residual(resid,down,self.x["layer_out"])

    def build(self, obj, out):
        x=self.x
        initial=self.g.external(data(x["layer_input"]))
        theta=self.g.external(data(x["theta"]))
        n=x["normalized"]
        with self.model.open("rb") as weights:
            act=self.norm_quant(initial,x["input_gamma"],n)
            q=self.projection(weights,0,"self_attn.q_proj",n,act)
            k=self.projection(weights,1,"self_attn.k_proj",n,act)
            v=self.projection(weights,2,"self_attn.v_proj",n,act)
            rq=self.rotary(q,True,theta)
            rk=self.rotary(k,False,theta)
            cache,views=self.append_kv(rk,v)
            attn=self.gqa(rq,q,views)
            self.g.tma(0,attn,LIVE,8192)
            self.g.sync(1)
            oa=self.g.quant(fp(x["o_input"]),LIVE,self.pc["quant"])
            o=self.projection(weights,3,"self_attn.o_proj",x["o_input"],oa)
            resid=self.residual(initial,o,x["post_attention"])
            final=self.ffn(weights,resid)
        g=self.g
        fixture(out,g.image(obj),self.code,bytes(g.init),bytes(g.gold),g.counts,
                output_offset=RESULT,mailbox=bytes(g.mail),scope="complete Layer 3, two-token causal path",
                ctx=2,c31l_layer=3,final_ddr=final,final_bytes=4096,
                kv_ddr=cache,kv_bytes=1088,kv_prior_input_format="exact decoded historical KV8 window",
                projection_stages=g.stages,compact_records=len(g.records))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("table","weights","captured","proj_lib","obj","out"):
        p.add_argument(n,type=Path)
    a=p.parse_args()
    AttentionLayer(a.table,a.weights,a.captured,a.proj_lib).build(a.obj,a.out)


if __name__=="__main__":
    main()
