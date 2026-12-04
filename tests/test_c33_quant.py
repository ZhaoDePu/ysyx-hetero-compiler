import unittest

from tools.c33.quant import Oracle, Layout, program


class QuantTest(unittest.TestCase):
    def test_g64_exact_half_away_and_zero_group(self):
        o = Oracle.from_values([0.0] * 64)
        self.assertEqual(o.step, 1)
        self.assertEqual(o.half, 0x0100)
        self.assertEqual(o.panel, bytes(512))
        x = [254 / 65536, -3 / 65536, 1.5 / 65536, -1.5 / 65536]
        o = Oracle.from_values(x + [0.0] * 60)
        self.assertEqual(o.step, 2)
        self.assertEqual(o.half, 0x0200)
        self.assertEqual(o.panel[:4], bytes((127, 254, 1, 255)))
        self.assertEqual(o.panel[8:64], bytes(56))

    def test_signed_zero_and_interleaved_rows(self):
        x = [1.0] + [0.0] * 7 + [-0.0, -1.0] + [0.0] * 54
        o = Oracle.from_values(x)
        self.assertEqual(o.panel[0], 127)
        self.assertEqual(o.panel[64:66], bytes((0, 129)))

    def test_vc_layout_bounded_at_all_model_widths(self):
        for groups in (1, 16, 32, 56, 96):
            layout = Layout(groups)
            self.assertLessEqual(layout.size, 0x90000)
            self.assertEqual(layout.offset(1), layout.slot_bytes)
            self.assertEqual(len(layout.constants()), 6 * layout.slot_bytes)
        self.assertLessEqual(len(program()), 1024)
        with self.assertRaises(ValueError):
            Layout(97)


if __name__ == "__main__":
    unittest.main()
