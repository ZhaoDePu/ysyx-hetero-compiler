import unittest
from dataclasses import replace

from hetero_compiler.c22_plan import (
    Fence, HALF, Job, build_graph, head_graph, memory_map,
    validate_map, validate_queue,
)


class C22PlanTests(unittest.TestCase):
    def setUp(self):
        self.regions = memory_map()

    def test_valid_map_and_decode_graph(self):
        validate_map(self.regions, 4600)
        result = validate_queue(build_graph(), self.regions)
        self.assertGreater(result["jobs"], 24 * 24)
        self.assertEqual(result["tokens"], result["jobs"] - 1)
        self.assertEqual(validate_queue(head_graph(), self.regions, "head")["jobs"], 16)

    def test_range_can_neither_cross_half_nor_alias_live_bytes(self):
        with self.assertRaisesRegex(ValueError, "half boundary"):
            validate_map(self.regions + [replace(self.regions[0], name="cross", start=HALF - 4, size=8)], 4600)
        with self.assertRaisesRegex(ValueError, "SRAM collision"):
            validate_map(self.regions + [replace(self.regions[0], name="alias")], 4600)
        with self.assertRaisesRegex(ValueError, "instruction image"):
            validate_map(self.regions, 12288)

    def test_armed_gpu_wait_allows_later_independent_producer(self):
        queue = [Job("gpu", "SC", read=("h0.vector_a",), wait=(0, 1)),
                 Job("prefetch", "TMA", write=("h0.vector_a",), signal=(0, 1)),
                 Fence("prefetch"), Fence("gpu")]
        self.assertEqual(validate_queue(queue, self.regions)["tokens"], 1)
        with self.assertRaisesRegex(ValueError, "deadlock"):
            validate_queue([queue[0], Fence("gpu"), queue[1], Fence("prefetch")], self.regions)

    def test_weight_ping_pong_and_cross_half_guard(self):
        queue = [Job("compute", "TC", read=("h0.weight",), write=("h0.dot",)),
                 Job("prefetch", "TMA", write=("h1.weight",)),
                 Fence("prefetch"), Fence("compute")]
        self.assertEqual(validate_queue(queue, self.regions)["jobs"], 2)
        queue[1] = replace(queue[1], write=("h0.weight", "h1.weight"))
        with self.assertRaisesRegex(ValueError, "cross-half"):
            validate_queue(queue, self.regions)

    def test_producer_must_not_overwrite_ready_token(self):
        queue = [Job("first", "TMA", signal=(0, 1)), Fence("first"),
                 Job("second", "TMA", signal=(0, 2)),
                 Job("consumer1", "VC", wait=(0, 1)), Fence("consumer1"), Fence("second"),
                 Job("consumer2", "VC", wait=(0, 2)), Fence("consumer2")]
        with self.assertRaisesRegex(ValueError, "reused"):
            validate_queue(queue, self.regions)

    def test_unfenced_producer_consumer_is_a_hazard(self):
        queue = [Job("dma", "TMA", write=("h1.vector_a",)),
                 Job("gpu", "SC", read=("h1.vector_a",)),
                 Fence("dma"), Fence("gpu")]
        with self.assertRaisesRegex(ValueError, "unordered SRAM access"):
            validate_queue(queue, self.regions)
        with self.assertRaisesRegex(ValueError, "orphaned token"):
            validate_queue([Job("gpu", "SC", wait=(1, 1)), Fence("gpu")], self.regions)


if __name__ == "__main__":
    unittest.main()
