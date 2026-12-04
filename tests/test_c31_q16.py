
import random
import struct
import unittest

from tools.c31.q16 import binary32, samples


class FullRangeQ16(unittest.TestCase):
    def test_exact_words_at_extremes_and_halfway(self):
        for raw, fp in (
            (-2147483648,0xc7000000),(-2147483647,0xc7000000),
            (-4194305,0xc2800002),(-4194304,0xc2800000),(-1,0xb7800000),
            (0,0),(1,0x37800000),(4194303,0x427ffffc),(4194304,0x42800000),
            (4194305,0x42800002),(16777217,0x43800000),(16777219,0x43800002),
            (2147483647,0x47000000),
        ):
            self.assertEqual(binary32(raw),fp,f"raw={raw}")

    def test_exact_oracle_for_every_high_half_and_rounding_shift(self):
        population=[raw for high in range(-32768,32768) for raw in (high*65536,high*65536+65535)]
        population.extend(samples())
        for raw in population:
            self.assertEqual(binary32(raw),struct.unpack("<I",struct.pack("<f",raw/65536.0))[0])

    def test_assembled_macro_is_bounded(self):
        from tools.c31.q16 import assemble_macro
        words, entries=assemble_macro()
        self.assertEqual(entries,{"Q16_TO_FP32":0})
        self.assertLessEqual(len(words), 192)

    def test_rejects_outside_s32(self):
        for bad in (-2147483649,2147483648):
            with self.assertRaises(ValueError):
                binary32(bad)


if __name__=="__main__":
    unittest.main()
