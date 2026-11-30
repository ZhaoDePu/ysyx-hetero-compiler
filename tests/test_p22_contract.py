import unittest

from runtime.p22_contract import pool_plan as p
from runtime.p22_contract import runtime_layout


class P22ContractTests(unittest.TestCase):
    def setUp(self):
        self.spans = {span.name: span for span in p.layout(516950656)}
        self.links = self.spans["link_headers"]
        self.allocations = tuple(self.spans[k] for k in ("cmdq0", "cmdq1"))
        self.first = p.BASE + self.links.offset
        self.second = self.first + p.HEADER.size
        self.c0, self.c1 = [p.BASE + span.offset for span in self.allocations]
        self.headers = {
            self.first: p.link_header(p.LIMIT, self.c0, self.second, 0),
            self.second: p.link_header(p.WORDS - p.LIMIT, self.c1, 0, 1),
        }

    def walk(self):
        return p.walk_links(self.headers, self.first, self.links, self.allocations)

    def test_layout_fits_with_original_guard_and_aligned_kv(self):
        self.assertEqual(self.spans["kv8"].size, 13369344)
        self.assertEqual(self.spans["kv8"].offset % 4096, 0)
        self.assertEqual(self.spans["tail_guard"].size, 524288)
        self.assertEqual(self.spans["unallocated"].size, 311536)
        self.assertEqual(self.spans["tail_guard"].end, 512 << 20)

    def test_real_link_layout_reserves_fetch_padding_without_p22l_headers(self):
        spans = {x.name: x for x in runtime_layout.layout(516950656)}
        self.assertNotIn("link_headers", spans)
        self.assertEqual(spans["cmdq0"].offset, 0x1fcc1000)
        self.assertEqual(spans["cmdq1"].size, 470688)
        self.assertEqual(spans["unallocated"].size, 311648)
        self.assertEqual(spans["guard"].size, 524288)
        with self.assertRaises(ValueError):
            runtime_layout.layout(516950656, 262145, 58834)

    def test_two_segments_fit_legacy_count_limit(self):
        self.assertEqual(self.walk(), [(self.c0, 262144), (self.c1, 58834)])
        self.assertEqual(p.crc32c(b"123456789"), 0xe3069283)

    def test_reject_crc_and_cycle(self):
        old = self.headers[self.second]
        self.headers[self.second] = bytes([old[0]]) + bytes([old[1] ^ 1]) + old[2:]
        with self.assertRaises(ValueError):
            self.walk()
        self.headers[self.second] = p.link_header(58834, self.c1, self.first, 1)
        with self.assertRaisesRegex(ValueError, "cycle"):
            self.walk()

    def test_reject_count_overflow_protected_pointer_and_duplicate_extent(self):
        for count, cursor, message in (
            (262145, self.c1, "invalid command"),
            (1, p.BASE + self.spans["tail_guard"].offset, "invalid command"),
            (1, self.c0, "overlapping command"),
            (1, p.BASE, "overlaid extent"),
        ):
            with self.subTest(message=message):
                self.headers[self.second] = p.link_header(count, cursor, 0, 1)
                with self.assertRaises(ValueError):
                    self.walk()

    def test_hp_routes_cover_every_byte_and_stay_in_4k_page(self):
        start, extent = p.BASE + 32, 12288 * 3 + 64
        counts = {port: 0 for port in p.PORTS}
        cursor = start
        for port, addr, count in p.route_weights(start, extent, (4, 4, 3)):
            self.assertEqual(addr, cursor)
            self.assertEqual(count % 32, 0)
            self.assertTrue(0 < count <= 4096 and addr % 4096 + count <= 4096)
            cursor += count
            counts[port] += count
        self.assertEqual(cursor, start + extent)
        self.assertEqual(sum(counts.values()), extent)
        for port, weight in zip(p.PORTS, (4, 4, 3)):
            self.assertLessEqual(abs(counts[port] - extent * weight / 11), 4096)


if __name__ == "__main__":
    unittest.main()
