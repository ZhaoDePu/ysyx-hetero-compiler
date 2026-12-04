import struct
import unittest

from tools.c37.abi import Entry, i2f, link_pages, q16_bits, quant_descriptor, quant_reference


class Gen22Tests(unittest.TestCase):
    def test_i2f_boundaries(self):
        self.assertEqual(i2f(2, 3), 0xD2300000)
        for code, expected in [(-2**31, 0xc7000000), (2**31-1, 0x47000000),
                               (2**24+1, 0x43800000), (2**24+3, 0x43800002),
                               (-65536, 0xbf800000), (0, 0)]:
            self.assertEqual(q16_bits(code), expected)
        with self.assertRaises(ValueError):
            i2f(8, 0)

    def test_quant_preflight(self):
        d = quant_descriptor(0x4000, 0x40000, 0x100000, 56)
        self.assertEqual((d >> 64) & 15, 13)
        self.assertEqual((d >> 68) & 255, 55)
        self.assertEqual((d >> 76) & 4095, 4)
        self.assertEqual((d >> 88) & 4095, 8)
        self.assertEqual((d >> 100) & 4095, 3)
        self.assertEqual(quant_descriptor(0x4000, 0x8000, None, 2) >> 100, 0)
        quant_descriptor(0x4000, 0x8000, 0x10000, 2, in_stride=0)
        for args, kwargs in [
            ((0, 0x8000, None, 1), {}),
            ((0x3fc0, 0x8000, None, 1), {}),
            ((0x4000, 0x4000, None, 1), {}),
            ((0x4000, 0x1ffe40, None, 1), {}),
            ((0x4000, 0x8000, 0x8200, 2), {}),
            ((0x4000, 0x8000, None, 2), {"a_stride": 7}),
            ((0x4000, 0x8000, 0x10000, 2), {"scale_stride": 0}),
            ((0x4000, 0x8000, 0x10000, 2), {"in_stride": 1}),
            ((0x4000, 0x8000, None, 257), {}),
        ]:
            with self.subTest(args=args, kwargs=kwargs), self.assertRaises(ValueError):
                quant_descriptor(*args, **kwargs)

    def test_quant_reference_has_no_signed_overflow(self):
        x = [struct.unpack("<f", bytes.fromhex("00008047"))[0], -65536.] + [0.]*62
        panel, scale = quant_reference(x)
        self.assertEqual(panel[:8], bytes([127,129])+bytes(6))
        self.assertEqual(len(panel), 512)
        self.assertEqual(scale[2:], bytes(62))
        self.assertEqual(quant_reference([0.]*64)[1][:2], b"\x00\x01")
        with self.assertRaises(ValueError):
            quant_reference([0.]*63+[float('nan')])

    def test_page_offsets_and_mailbox_mode(self):
        words = struct.pack("<II", i2f(2,3), 0x00000000)
        blob, entries = link_pages(({"one":words}, {"two":words}))
        self.assertEqual(len(blob),4096)
        self.assertEqual(blob[2048:2056], words)
        self.assertEqual(entries["two"], Entry(1,0))
        desc = entries["two"].descriptor(0x8000, 1, 1, mailbox="index")
        self.assertEqual((desc >> 64) & 15, 11)
        with self.assertRaises(ValueError):
            link_pages(({"long":words*257}, {}))
        with self.assertRaises(ValueError):
            entries["two"].descriptor(0x2000, 1, 1)
