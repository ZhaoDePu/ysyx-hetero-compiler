import struct
import unittest

from tools.c30.schedule import tc, transfer
from tools.c32.g64_tile import CFG, TC_OUT, WEIGHT
from tools.c33.quant_case import QUANT, vc_descriptor
from tools.c37.recipe import DDR, Part, symbol
from tools.c38.schedule import EARLY_CAST, PAIR_CAST, cached_recurrence, decode, encode, rewrite, tma_pair, tile


class Schedule(unittest.TestCase):
    def test_pair_and_odd_tail_preserve_native_geometry(self):
        g=96
        d=tma_pair(g,1)
        self.assertEqual((d>>126)&4095,1)
        self.assertEqual((d>>162)&0xffffff,g*1152)
        self.assertEqual((d>>208)&0x3fffff,0x8000)
        self.assertEqual((d>>114)&4095,g-1)
        self.assertEqual((d>>80)&0x3fffff,CFG)
        self.assertEqual(tile(g,1,1)[0]&0x3fffff,CFG+0x18000)

    def test_rewrite_lowered_projection_without_relocating_the_result(self):
        groups=16
        pitch=1152*groups
        ld0=transfer("w",0,DDR,WEIGHT,pitch).descriptor
        ld1=transfer("cfg",1,DDR+1024,CFG,128,groups,1152,192).descriptor
        ld0=(ld0&~((1<<48)-1))|symbol(10,0)
        ld1=(ld1&~((1<<48)-1))|symbol(10,1024)
        job=tc("p",1,64,groups,dict(weight=[WEIGHT,WEIGHT+pitch],
                                   configuration=[CFG,CFG+192*groups],
                                   b0_stride_lines=18,b1_stride_lines=18),TC_OUT).descriptor
        job=(job&~(((1<<22)-1)<<22))|QUANT<<22
        stream=[Part(133,(3,pitch))]+[Part(q,struct.unpack("<8I",x.to_bytes(32,"little")))
                                      for q,x in zip((128,129,131),(ld0,ld1,job))]+[Part(0)]
        out,shapes=rewrite([stream])
        self.assertEqual(shapes,[16])
        self.assertEqual(out,[[Part(139,(3,0,symbol(10,0))),Part(0)]])
        table,encoded=encode(out)
        self.assertEqual(decode(table,encoded[0]),out[0])
        with self.assertRaises(ValueError):
            rewrite([stream[:2]+stream[3:]])


    def test_early_cast_splits_exactly_at_completed_pair_boundary(self):
        g, count, pc = 16, 192, 73
        pitch = g*1152
        ld0 = transfer("w",0,DDR,WEIGHT,pitch).descriptor & ~((1<<48)-1)
        ld1 = transfer("cfg",1,DDR+1024,CFG,128,g,1152,192).descriptor & ~((1<<48)-1)
        stream=[Part(133,(count,pitch)), Part(128,struct.unpack("<8I",(ld0|symbol(10,0)).to_bytes(32,"little"))),
                Part(129,struct.unpack("<8I",(ld1|symbol(10,1024)).to_bytes(32,"little"))), Part(131,tile(g,0,0))]
        for addr in (TC_OUT,TC_OUT+64):
            stream.append(Part(132,struct.unpack("<8I",vc_descriptor(pc,count,addr,10,2).to_bytes(32,"little"))))
        stream.append(Part(0))
        rewritten,_=rewrite([stream],pc)
        self.assertEqual(rewritten[0][1], Part(132,struct.unpack("<8I",
            vc_descriptor(PAIR_CAST,count-EARLY_CAST,TC_OUT+256*EARLY_CAST,10,2).to_bytes(32,"little"))))

    def test_dn_cached_key_keeps_the_order_of_both_fp32_dot_passes(self):
        from tools.vc_asm import disassemble
        words=disassemble(cached_recurrence(),{"cached_dn":0})
        self.assertEqual(words.count("LOAD v1 0x3"),1)
        self.assertEqual(words.count("ROWLOAD v1 0x0 0x0"),2)
        self.assertIn("LOAD s0 0x0\nLOAD s1 0x1\nLOOP work",words)
