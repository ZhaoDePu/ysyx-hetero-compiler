import struct
import unittest

import numpy as np

from tools.c35 import head, history


class PackedHistoryTests(unittest.TestCase):
    def test_all_signed_bytes_and_scale_lane_order(self):
        codes = np.tile(np.arange(-128, 128, dtype="i1"), (4, 1))
        scales = np.array([2**-16, 3 * 2**-16, 2**-8, 0.25], dtype="<f4")
        token = codes.tobytes() + scales.tobytes() + bytes(48)
        got = history.decode(token)
        self.assertEqual(got.tobytes(), (codes.astype("<f4") * scales[:, None]).tobytes())
        self.assertEqual(history.decode(token * 8).shape, (8, 4, 256))

    def test_wire_rejects_bad_record_or_scale(self):
        for blob in (b"", bytes(1087), bytes(1088),
                     bytes(1024) + struct.pack("<4f", 1, 1, float("nan"), 1) + bytes(48)):
            with self.assertRaises(ValueError):
                history.decode(blob)

    def test_top1_preserves_shared_a8_and_dynamic_scales(self):
        for groups in (16,32):
            base = head.reduction_base(groups)
            self.assertGreaterEqual(base, 0x10000+2*history.LINE*groups*8)
            self.assertNotEqual(base+6*65536*4, head.CFG)

    def test_microcode_and_audited_workspace_fit(self):
        for ctx, expected in ((2, 32), (8, 128)):
            layout = history.Layout(ctx)
            self.assertEqual(layout.rows, expected)
            self.assertLessEqual(history.SRAM + 6 * layout.slot, 2 << 20)
        self.assertLessEqual(sum(map(len, history.microcode().values())), 288)
