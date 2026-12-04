"""C30 mailbox fixture emits actual Gen2.1 TC and TMA records."""
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.c30 import mailbox_fixture as fixture


class C30MailboxFixtureTest(unittest.TestCase):
    def test_dense_job_geometry(self):
        job = fixture.tc(fixture.OUTPUT)
        self.assertEqual(job >> 158 & 31, 31)
        self.assertEqual(job >> 163 & 1023, 1)
        self.assertEqual(job >> 88 & ((1 << 22) - 1), fixture.OUTPUT)
        self.assertEqual(job >> 234, 0)

    def test_native_board_and_branch_record_tables(self):
        # ebreak is sufficient here to test the fixture image layout.
        code = struct.pack("<I", 0x00100073)
        board = fixture.tcm_binaries(code, board=True)
        branch, explicit = fixture.tcm_binaries(code)
        self.assertEqual(struct.unpack_from("<III", board, 1024), (1152, 3, 2))
        self.assertEqual([struct.unpack_from("<I", board, 1184 + 64*x)[0] & 7
                          for x in range(3)], [0, 3, 2])
        self.assertEqual(struct.unpack_from("<III", branch, 1024), (1152, 2, 6))
        self.assertEqual(struct.unpack_from("<5I", branch, 1216),
                         (fixture.FIRST, 1280, 1344, 1, 2))
        self.assertEqual(struct.unpack_from("<III", explicit, 1024), (1152, 3, 3))
        self.assertEqual(struct.unpack_from("<II", explicit, 1280), (2, 512))

    def test_sram_activations_change_and_weight_panels_stay(self):
        a1, a2 = fixture.sram_input(1), fixture.sram_input(2)
        start = fixture.PANEL[0] - fixture.BASE
        self.assertEqual(a1[:start], a2[:start])
        self.assertEqual(a1[start:start+1024], bytes([1])*1024)
        self.assertEqual(a2[start:start+1024], bytes([2])*1024)
        self.assertEqual(a1[start+1024:], a2[start+1024:])


if __name__ == "__main__":
    unittest.main()
