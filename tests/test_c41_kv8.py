"""Boundary checks for the signed native import and private history layout."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from tools.c37.abi import check_macro
from tools.c37.recipe import Part, symbol
from tools.c38.schedule import decode, encode
from tools.c41 import cache, gqa, kv8


class NativeKv8Test(unittest.TestCase):
    def test_i2f_centering_rounds_exact_signed_bytes(self):
        rng=np.random.default_rng(41)
        edge=np.array([0,1,127,128,0x7fff80,0x7ffffe,0x7fffff,0x800000,
                       0x800001,0x800080,0xffff80,0xfffffe,0xffffff],dtype=np.uint32)
        lower=np.r_[edge,rng.integers(1<<24,size=1536,dtype=np.uint32)]
        high=np.arange(256,dtype=np.uint32)[:,None]
        for shift in (0,8,16,24):
            # A shifted word always has zero fill in the lower shift bits.
            word=(high<<24)|(lower&(0xffffff^((1<<shift)-1)))
            f32=word.view(np.int32).astype(np.float32)/np.float32(65536.0)
            sign=(word<<8).view(np.int32)<0
            delta=np.where(sign,np.float32(-0.75),np.float32(-0.25))
            rounded=(f32/np.float32(256)+delta+np.float32(12582912))-np.float32(12582912)
            expected=high.astype(np.uint8).view(np.int8)
            self.assertTrue(np.all(rounded==expected))
            self.assertFalse(np.any(np.signbit(rounded[rounded==0])))
        for code,size in ((kv8.unpack(),31),(kv8.transpose(),18),(kv8.attention_update(),31)):
            check_macro(code)
            self.assertLessEqual(len(code),4*size)

    def test_short_gqa_accepts_only_the_audited_geometry(self):
        def sequence(head):
            return [
                Part(138,(1,1024)),
                Part(128,(symbol(24+head,0),0,0x04000000,0x3d8,0,0,0,0)),
                Part(129,(symbol(26+head,0),0,0x08000000,0x3d8,0,0,0,0)),
                Part(132,(0xfffc20d9,0x04600003,8,0,0,0,0,0)),
            ]
        original=4*sequence(0)+4*sequence(1)+[Part(0)]
        expected=[Part(140,(h,)) for h in [0]*4+[1]*4]+[Part(0)]
        compiled=gqa.rewrite(original)
        self.assertEqual(compiled,expected)
        words,(recipe,)=encode([compiled])
        self.assertEqual(decode(words,recipe),expected)
        original[1]=Part(128,(symbol(24,64),)+original[1].words[1:])
        with self.assertRaises(ValueError):
            gqa.rewrite(original)

    def test_private_views_fit_disjoint_pool_intervals(self):
        for width, initial_peak in ((4096,509575168),(8192,1234563072)):
            with self.subTest(width=width), tempfile.TemporaryDirectory() as folder:
                case=Path(folder)
                hidden=initial_peak-width
                scratch=hidden-4*cache.MIB
                (case/"case.json").write_text(json.dumps(dict(context_ready=True,context_capacity=128,
                                       pool_bytes=initial_peak,second_hidden=hidden,scratch=scratch)))
                (case/"board.bin").write_bytes(struct.pack("<9I",0,initial_peak,0,0,hidden,0,0,0,0))
                cache.enable(case)
                result=json.loads((case/"case.json").read_bytes())
                self.assertEqual(result["history_view"],scratch+3*cache.MIB)
                self.assertEqual(result["history_view"]+cache.VIEWS,result["second_hidden"])
                self.assertEqual(result["pool_bytes"],initial_peak+2*cache.MIB)
                with self.assertRaises(ValueError):
                    cache.enable(case)


if __name__=="__main__":
    unittest.main()
