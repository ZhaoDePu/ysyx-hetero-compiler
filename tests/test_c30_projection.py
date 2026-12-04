from pathlib import Path
import unittest

import numpy as np

from tools.c30.projection import ACT, BANKS, OUT, dense_group, descriptor
from tools.vc_asm import assemble


class TestGen21Projection(unittest.TestCase):
    def test_independent_dense_banks_and_stride_fit(self):
        for fmt, group, groups in ((1, 64, 32), (2, 32, 64)):
            for bank in (0, 1):
                with self.subTest(fmt=fmt, bank=bank):
                    q = descriptor(fmt, group, groups, bank)
                    word = lambda bit, width: (q >> bit) & ((1 << width) - 1)
                    self.assertEqual([word(22*i, 22) for i in range(5)],
                                     [BANKS[bank], ACT, BANKS[bank]+192,
                                      BANKS[bank]+192+group*8, OUT+128*bank])
                    self.assertEqual(word(158, 5), 31)
                    self.assertEqual(word(163, 10), groups-1)
                    stride = (192+2*group*8)//64
                    self.assertEqual([word(bit, 12) for bit in (173,185,197,209)],
                                     [stride,group//8,stride,stride])
                    self.assertLessEqual(groups*stride*64, 65536)

    def test_dense_pack_reconstructs_each_k4_and_leaves_no_half_line(self):
        for group in (32, 64):
            rng = np.random.default_rng(84)
            codes = rng.integers(0, 256, (32,group//2), dtype=np.uint8)
            scales = (3+100*np.arange(32)).astype("<u2")
            zp = np.tile(np.arange(16, dtype=np.uint8),2)
            blob = dense_group(codes,scales,zp,247)
            self.assertEqual(len(blob), 192+16*group)
            self.assertEqual(blob[:16], bytes(zp[0::2] | (zp[1::2]<<4)))
            self.assertEqual(blob[64:128], scales.tobytes())
            self.assertEqual(blob[128:130], b"\xf7\x00")
            for bank, start in enumerate((192,192+group*8)):
                b = blob[start:start+group*8]
                for k in range(group//4):
                    for c in range(16):
                        at = k*32+c*2
                        self.assertEqual(b[at:at+2], codes[bank*16+c,k*2:k*2+2].tobytes())


    def test_bounded_cast_formula_and_program_encoding(self):
        q16 = np.array([-(1<<22), -65537, -1, 0, 1, 65537, (1<<22)-1], dtype="<i4")
        bias = np.array([0x4b400000], dtype="<i4")
        observed = ((q16+bias).view("<f4")-bias.view("<f4")) * np.float32(2.0**-16)
        expected = q16.astype("<f4") * np.float32(2.0**-16)
        self.assertEqual(observed.tobytes(), expected.tobytes())
        source = Path(__file__).resolve().parents[1] / "tools" / "c30" / "projection_q16.vcs"
        blob, entries = assemble(source.read_text())
        self.assertEqual(len(blob), 40)
        self.assertEqual(entries, {"Q16_TO_FP32_BOUNDED": 0})
