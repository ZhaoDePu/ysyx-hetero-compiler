import unittest

import numpy as np

from tools.c23_quantize import GROUP, SCALE, calibrated_w4
from tools.c12_smoothquant import pack4


class C23QuantizeTests(unittest.TestCase):
    def test_signed_endpoints_and_zero_group_use_exact_q24(self):
        weight = np.zeros((2, GROUP), dtype=np.float32)
        weight[0, :2] = [-8 / 64, 7 / 64]
        codes, scales = calibrated_w4(weight, np.ones(GROUP, dtype=np.float32))
        self.assertEqual(scales[:, 0].tolist(), [SCALE // 64, 1])
        self.assertEqual(int(pack4(codes)[0, 0, 0]), 0x78)
        np.testing.assert_array_equal(codes[1], 0)

    def test_weighted_fit_can_trade_outlier_error_for_activation_channels(self):
        weight = np.full((1, GROUP), 0.1, dtype=np.float32)
        weight[0, 0] = 1
        importance = np.ones(GROUP, dtype=np.float32)
        importance[0] = 0
        codes, scales = calibrated_w4(weight, importance)
        fitted = codes[0, 0] * float(scales[0, 0]) / SCALE
        np.testing.assert_allclose(fitted[1:], weight[0, 1:], atol=3 / SCALE, rtol=0)
