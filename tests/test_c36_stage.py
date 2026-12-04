import unittest
from tools.c36.pool import Pool, LOW_LIMIT

class StagePoolTests(unittest.TestCase):
    def test_native_low_pool_uses_disjoint_banks(self):
        p = Pool(436871168, 128)
        self.assertLessEqual(p.peak, LOW_LIMIT)
        self.assertLess(p.dn(0, 17) + p.dn_bytes, p.dn(1, 0))
        self.assertEqual(p.kv(5, 127) + 1088, p.constants)
        self.assertLess(p.scratch, p.peak)
