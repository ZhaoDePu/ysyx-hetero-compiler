import struct
import unittest
from tools.c43.abi import Descriptor, MAGIC, SRAM, unpack_program, compile_program
from test_c42_gen3 import example_manifest


class ABI31(unittest.TestCase):
    def test_wire_words(self):
        d = Descriptor(1, 1, 17, 9, 7, 0x4002, 0x0c, 9, 0, 3584, 1024,
                       51, 52, 0x1200, 0x1300, 0x1400, 17)
        self.assertEqual(d.words(), (0x79110101, 0x090c4002, 3584, 1024, 51,
                                     52, 0x13001200, 0x00111400))

    def test_plan_modes_and_budget(self):
        for dual, count in ((True, 279), (False, 303)):
            for m in (1, 2, 3, 4):
                data, _ = compile_program(example_manifest(), dual=dual, m=m)
                header, commands, _ = unpack_program(data)
                self.assertEqual(struct.unpack_from("<Q", data)[0], MAGIC)
                self.assertEqual((header["desc_count"], header["active_slot_mask"]),
                                 (count, (1 << m)-1))
                self.assertEqual(commands[-1].opcode, 6)
                self.assertEqual(commands[0].mask, 7 if m == 3 else 0)
                self.assertLess(len(data), 16384)
                bad = bytearray(data)
                struct.pack_into("<I", bad, 68, 0x8000)
                with self.assertRaisesRegex(ValueError, "forward"):
                    unpack_program(bad)


    def test_ffn_does_not_read_stale_a8(self):
        for dual in (False,True):
            data, side=compile_program(example_manifest(),dual=dual,m=4)
            _,commands,_=unpack_program(data)
            for command,note in zip(commands,side["commands"],strict=True):
                if note["name"]=="down_residual":
                    self.assertEqual(command.src0*64,SRAM["ffn_a8"][0])
                if note["name"] in ("gate_up_swiglu_quant","up_swiglu_quant"):
                    self.assertNotEqual(command.src0,command.dst)
                    self.assertEqual(command.dst*64,SRAM["ffn_a8"][0])
