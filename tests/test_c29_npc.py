import struct
import unittest

from firmware.gen2_npc.build import fence, push, tma
from tools.c29.npc_bench import projection
from tools.c29.npc_hot import compile_hot, li


class TestNPC(unittest.TestCase):
    def test_realistic_mixed_schedule(self):
        sequence = projection({"descriptor": "0x180000"}, 16)
        out = compile_hot(sequence, 3)
        self.assertEqual((out.loop_pushes, out.repetitions), (3, 16))
        self.assertEqual(out.stage_writes_on_entry, 13)
        self.assertLessEqual(out.loop_instructions, 3 * 16)
        loop = out.asm.split("again:\n")[1].split("bne x3")[0]
        self.assertEqual(loop.count("sw x0, 100(x1)"), 3)
        self.assertNotIn("lw ", loop)

    def test_nonaffine_descriptor_rejected(self):
        sequence = [push(0, v) for v in (4, 8, 13)]
        with self.assertRaisesRegex(ValueError, "not affine"):
            compile_hot(sequence, 1)

    def test_wait_hazard_and_edge_schedule(self):
        seq = [push(3, 0, [(1, 1, True)])] * 2
        with self.assertRaisesRegex(ValueError, "outside the issued tickets"):
            compile_hot(seq, 1)
        before = [push(1, tma(0x800000000, 0, 0x100000, 4))]
        after = [push(2, 0, [(3, 1, True)])]
        out = compile_hot(seq, 1, before=before, after=after)
        self.assertEqual(out.asm.count("sw x0, 100(x1)"), 3)

    def test_wait_or_reserved_words_do_not_silently_compile(self):
        with self.assertRaisesRegex(ValueError, "well-formed"):
            compile_hot([fence(127)], 1)
        a = bytearray(push(0, 0))
        struct.pack_into("<I", a, 32, 7)
        with self.assertRaisesRegex(ValueError, "well-formed"):
            compile_hot([a], 1)

    def test_word_immediate_extremes(self):
        self.assertEqual(li("x2", 0xFFFFFFFF), ["addi x2, x0, -1"])
        self.assertEqual(li("x2", 0xFFFFF800), ["addi x2, x0, -2048"])
        self.assertEqual(li("x2", 0x7FFFFFFF), ["lui x2, 0x80000", "addi x2, x2, -1"])
