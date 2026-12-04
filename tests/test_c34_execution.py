import struct
import unittest

import numpy as np

from tools.c34.execution import compact, RTILE
from tools.c34.kv import encode, quantize_head, SCALE_BYTES


class C34ExecutionTest(unittest.TestCase):
    def test_compact_command_preserves_queue_control(self):
        descriptor = ((1 << 255) | 0x123).to_bytes(32, "little")
        row = descriptor + struct.pack("<8I", 4, 0, 0, 0, 0, 0, 0, 0)
        self.assertEqual(len(compact(row)), RTILE)
        self.assertEqual(compact(row), struct.pack("<I", 4) + descriptor)
        invalid = bytearray(row)
        invalid[38] = 1
        with self.assertRaises(ValueError):
            compact(invalid)

    def test_fences_and_repeats_use_one_aligned_word(self):
        from firmware.gen2_npc.build import fence
        self.assertEqual(compact(fence(3)),struct.pack("<I",0x203))
        command = struct.pack("<I", 192).ljust(52,b"\0")+struct.pack("<III",5,0,0)
        self.assertEqual(compact(command),struct.pack("<I",0x5c0))

    def test_kv8_state_layout_and_ties(self):
        values = np.zeros((4, 256), "<f4")
        values[0, :4] = [254/65536, -3/65536, 1.5/65536, -1.5/65536]
        code, scale, mixed = quantize_head(values[0])
        self.assertEqual(scale, 2/65536)
        self.assertEqual(bytes(code[:4]), b"\x7f\xfe\x01\xff")
        np.testing.assert_array_equal(mixed[:4], [254/65536, -4/65536, 2/65536, -2/65536])
        state, _ = encode(values)
        self.assertEqual(len(state), 1088)
        self.assertEqual(state[:4], bytes(code[:4]))
        self.assertEqual(struct.unpack_from("<f", state, 1024)[0], scale)
        self.assertEqual(state[1024+16:1024+SCALE_BYTES], bytes(48))
