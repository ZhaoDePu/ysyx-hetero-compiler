import struct
import unittest

from tools.c34.top1 import code
from tools.c38.schedule import cached_recurrence, tile, tma_pair, word_list
from tools.c39 import turbo
from tools.vc_asm import disassemble


class C39Tests(unittest.TestCase):
    def test_recurrence_uses_non_fused_multiply_add(self):
        old = disassemble(cached_recurrence(), {"before": 0}).splitlines()
        new = disassemble(turbo.recurrence(), {"after": 0}).splitlines()
        self.assertEqual([i for i in old if " 0x9 0x0 0x0" in i],
                         [i for i in new if " 0x9 0x0 0x0" in i])
        self.assertEqual(len(old), len(new))
        self.assertIn("EXEC s3 s6 s3 s2 0x2 0x0 0x0", new)
        self.assertIn("EXEC v0 v0 s0 v1 0x2 0x0 0x0", new)

    def test_top1_install_preserves_next_entry(self):
        old, merge = code()
        rom = bytearray(4096)
        rom[772*4:772*4+len(old)] = old
        rom = turbo.patch_window(rom)
        self.assertEqual(rom[(772+merge)*4:772*4+len(old)], old[merge*4:])
        ops = list(struct.iter_unpack("<I", rom[772*4:(772+merge)*4]))
        self.assertEqual(sum(w[0] >> 28 == 11 for w in ops), 1)

    def test_regions_are_disjoint(self):
        first, second = turbo.BANKS
        self.assertGreaterEqual(first, 0x4000)
        self.assertLessEqual(first + 9*65536, second)
        self.assertLessEqual(second + 9*65536, 0x200000)



    def test_hot_templates_keep_only_proven_descriptor_words_sticky(self):
        for groups in range(1, 81):
            for bank in range(2):
                left, right = tile(groups, bank, 0), tile(groups, bank, 1)
                self.assertEqual(left[4:], right[4:])
            ld0, ld1 = (word_list(tma_pair(groups, q)) for q in range(2))
            self.assertEqual(ld0[4:], (0, 0, 0, 0))
            self.assertEqual(ld1[4], 0x120000)
            self.assertEqual(ld1[7], 0)
