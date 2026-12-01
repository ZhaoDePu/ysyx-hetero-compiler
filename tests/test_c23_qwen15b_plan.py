import unittest

from tools.c23_qwen15b_plan import (
    CTX, HALF, KV_STRIDE, LAYERS, MAX_SEGMENT, POOL, POOL_BASE,
    Span, commands, ddr_pool, layout, tile_plan, validate,
)


class Phase23PlanTests(unittest.TestCase):
    def test_down_keeps_all_140_group_results_until_epilogue(self):
        down = next(x for x in tile_plan(4) if x["name"] == "mlp.down_proj")
        self.assertEqual((down["n"], down["k"], down["cols"]), (1536, 8960, 128))
        self.assertEqual(down["groups"], 140)
        self.assertEqual(down["windows"], "128+12")
        self.assertEqual(down["wbytes"], layout()["projection"][-1].length)

    def test_maximum_context_fits_and_does_not_spend_guard_space(self):
        command = commands(tile_plan(8), 1, CTX)
        self.assertEqual(command["segments_reserved"], 4)
        self.assertLessEqual(command["command_high"], command["segments_reserved"] * (MAX_SEGMENT - 1))
        pool = ddr_pool(988_000_000, command["bytes_reserved"])
        self.assertEqual(pool["end_pa_exclusive"], hex(POOL_BASE + POOL))
        self.assertEqual(pool["regions"][1]["length"], LAYERS * CTX * KV_STRIDE)
        self.assertEqual(pool["regions"][-1]["start"] + pool["regions"][-1]["length"], POOL)
        self.assertGreater(pool["free_before_guard"], 0)
        with self.assertRaises(ValueError):
            ddr_pool(POOL, command["bytes_reserved"])

    def test_attention_reuses_weight_region_only_after_projection(self):
        plan = layout()
        active = plan["projection"] + plan["common_half0"] + plan["attention_reuses_weight"]
        with self.assertRaises(ValueError):
            validate(active, HALF)
        with self.assertRaises(ValueError):
            validate([Span("unaligned", 1, 32)], HALF)
