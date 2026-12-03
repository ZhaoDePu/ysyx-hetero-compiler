import unittest

from tools.c29.tma_blocks import (
    BANK_BASES, STATE_ROWS, Geometry, projection_blocks, state_batches,
)
from firmware.gen2_npc.build import tma


class SuperBlockTests(unittest.TestCase):
    def test_w4_l0_queue_count_and_reuse(self):
        geo = Geometry(6144, 2048, 64, 1)
        plans = list(projection_blocks(geo, 65536, 0x800000000, 0))
        self.assertEqual(len(plans), 212)
        self.assertEqual(sum(p.jobs for p in plans), 6144)
        self.assertEqual([p.queue for p in plans[:4]], [0, 1, 0, 1])
        self.assertEqual(plans[2].wait_before_reuse, 0)
        self.assertTrue(all(p.ddr_offset % 4096 == 0 for p in plans))
        self.assertEqual(plans[0].descriptor,
                         tma(0x800000000, 0, BANK_BASES[0], 1024))
        self.assertLessEqual(geo.job_bytes * max(p.jobs for p in plans), 65536)

    def test_wrong_alignment_rejected(self):
        geo = Geometry(32, 64, 64, 1)
        with self.assertRaises(ValueError):
            list(projection_blocks(geo, 65536, 0x800000000, 64))
        with self.assertRaises(ValueError):
            list(projection_blocks(geo, 12288, 0x800000000, 0))
        with self.assertRaises(ValueError):
            Geometry(32, 128, 32, 0)

    def test_state_batch_does_not_overlap_weight_slots_or_committed_data(self):
        base = 0x800000000
        batches = list(state_batches(base, 0x200000, 0x300000, 64))
        self.assertEqual(len(batches), STATE_ROWS // 64)
        self.assertEqual(sum(x.bytes for x in batches), STATE_ROWS * 512)
        self.assertTrue(all(x.local >= BANK_BASES[x.queue] + 65536 for x in batches))
        self.assertGreaterEqual(batches[0].write_offset, 0x300000)
        self.assertEqual(batches[0].store_desc,
                         tma(base, 0x300000, batches[0].local, 512))
        with self.assertRaises(ValueError):
            list(state_batches(base, 0x200000, 0x200000, 64))

    def test_bind_scale_lines_and_wrap_k_group(self):
        import numpy as np
        from tools.c29.tma_blocks import bind_activation_scales

        g = Geometry(32, 2048, 64, 1)
        block = list(projection_blocks(g, 32768, 0x800000000, 0))[1]
        payload = bytearray([0xAB]) * block.bytes
        scales = np.arange(g.k_groups,dtype=np.uint16)[:,None] + 0x3c00
        bind_activation_scales(payload, block, g, scales)
        self.assertEqual(payload[:128], bytes([0xAB])*128)
        self.assertEqual(int.from_bytes(payload[128:130],"little"), 0x3c00+block.first_job)
        self.assertEqual(payload[130:192], bytes(62))
        self.assertEqual(payload[192:256], bytes([0xAB])*64)
        with self.assertRaises(ValueError):
            bind_activation_scales(payload, block, g, scales.astype(float))
