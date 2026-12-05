import unittest

import numpy as np

from tools.c37.abi import check_macro
from tools.c40.micro import cold, simd16
from tools.c40.precision import compare_logits
from tools.vc_asm import disassemble


class C40Tests(unittest.TestCase):
    def test_simd_reduces_both_dot_passes(self):
        code = simd16()
        check_macro(code)
        lines = disassemble(code, {"dn": 0})
        self.assertEqual(lines.count("EXEC v3 v0"), 2)
        self.assertEqual(lines.count("0x9 0x0 0x0"), 2)
        self.assertNotIn("EXEC s3 s3 s4", lines)
        self.assertNotIn("EXEC s5 s5 s4", lines)

    def test_cold_never_reads_prior_state(self):
        code = cold()
        check_macro(code)
        lines = disassemble(code, {"dn": 0})
        self.assertNotIn("LOAD v0 0x7", lines)
        self.assertIn("EXEC s5 s5 s4", lines)


    def test_logits_ulp_and_signed_zero(self):
        left=np.array([1.0,-1.0,0.0,-np.inf],dtype=np.float32)
        right=np.array([np.nextafter(np.float32(1),np.float32(2)), -1.0,-0.0,-np.inf],dtype=np.float32)
        stat=compare_logits(left,right)
        self.assertEqual(stat["elements"],3)
        self.assertEqual(stat["max_ulp"],1)
        self.assertEqual(stat["ulp_bins"]["0"],2)
        self.assertEqual(stat["exact_bits"],1)
