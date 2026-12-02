import unittest
import numpy as np

from tools.c25b.draft_sweep import acceptance
from tools.c25b.evaluate import chinese
from tools.gen2_pack import quantize
from tools.c25b.pv import BIAS, split_unsigned, split_dot, quantized_block


class SplitPVTests(unittest.TestCase):
    def test_all_u16_values_round_trip(self):
        q = np.arange(65536, dtype=np.uint16)
        hi, lo = split_unsigned(q)
        self.assertEqual(hi.dtype, np.int8)
        self.assertEqual(lo.dtype, np.int8)
        np.testing.assert_array_equal(hi.astype(np.int32) * 256 + lo + BIAS, q)

    def test_negative_values_and_overflow_bound(self):
        q = np.tile(np.array([0, 255, 256, 65535], np.uint16), 32)
        v = np.repeat(np.array([[-128, 127], [-1, 1]], np.int8), 64, axis=0)
        np.testing.assert_array_equal(split_dot(q, v), q.astype(np.int64) @ v)

    def test_binary_exponent_guards_carry_and_zero(self):
        q, unit = quantized_block(np.array([0, 16384, 65535.75], dtype=np.float32))
        self.assertEqual(unit, 2.0)
        np.testing.assert_array_equal(q, [0, 8192, 32768])
        q, unit = quantized_block(np.zeros(3, dtype=np.float32))
        np.testing.assert_array_equal(q, [0, 0, 0])
        self.assertEqual(unit, 0.0)


    def test_vc_magic_all_codes(self):
        q = np.arange(65536, dtype=np.float32)
        b = np.float32(12582912.0)
        iw = np.int32(0x4b400000 + 128)
        lo = ((q+b).view(np.int32)-iw).astype(np.int8)
        hi = ((b + (q/256-np.float32(127.5/256))).view(np.int32)-iw).astype(np.int8)
        np.testing.assert_array_equal(hi.astype(np.int32)*256+lo+BIAS,q)

    def test_verified_prefixes_and_bonus(self):
        expected = [1, 2, 3, 4, 5, 6, 7, 8]
        predicted = [1, 2, 0, 4, 5, 6, 7, 0]
        self.assertEqual(acceptance(expected, predicted, 3, 2), [2, 3])
        self.assertEqual(acceptance(expected, predicted, 1, 3), [1, 0, 1])

    def test_affine_refit_retains_old_objective_candidate(self):
        rng = np.random.default_rng(332)
        w = rng.normal(size=(32,128)).astype(np.float32)
        imp = np.exp(rng.normal(size=128)).astype(np.float32).reshape(2,64)
        def err(fit):
            q,s,z = quantize(w,imp.ravel(),1,64,fit_affine=fit)
            residual = w.reshape(32,2,64)-(q.astype(np.float32)-z[...,None])*s[...,None]
            return np.sum(imp*residual**2,axis=-1)
        self.assertTrue(np.all(err(True) <= err(False)))

    def test_holdout_drying_requires_an_answer_to_six_towels(self):
        self.assertFalse(chinese("dry", "六条毛巾同时晾晒，速度是一样的。既然每条毛巾在三小时内"))
        self.assertFalse(chinese("dry", "三条毛巾在三小时后都干了。六条毛巾所需时间是两倍。"))
        self.assertTrue(chinese("dry", "六条毛巾在三小时内也应该干了。"))
        self.assertTrue(chinese("dry", "六条毛巾需要三小时来完全干燥。"))
        self.assertTrue(chinese("chairs", "10"))
        self.assertFalse(chinese("chairs", "110"))
