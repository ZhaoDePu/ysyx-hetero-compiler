import unittest
from pathlib import Path

from tools.c28.plan import DEFAULT_DDR, IMAGE, Layout, Plan, make_image


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.layout=Layout.load()

    def test_mapping_and_alignment(self):
        self.layout.verify_markdown(Path("tools/c26/MAPPING.md"))
        self.assertEqual(self.layout.region("kv8").start,0x180000)
        self.assertEqual(self.layout.region("sc").end,0x200000)
        with self.assertRaises(ValueError):
            self.layout.claim("a0",1,64)
        with self.assertRaises(ValueError):
            self.layout.claim("a0",0,0x8040)

    def test_lifetimes(self):
        self.layout.live_ranges([("a0",0,64,1,3),("a0",0,64,3,5)])
        with self.assertRaises(ValueError):
            self.layout.live_ranges([("a0",0,64,1,4),("a0",0,64,3,5)])

    def test_tcm_capacity(self):
        code=bytes.fromhex("73001000")
        self.assertEqual(len(make_image(code,bytes(238*64))),IMAGE)
        with self.assertRaisesRegex(ValueError,"238"):
            make_image(code,bytes(239*64))

    def test_automatic_wait_and_ownership(self):
        plan=Plan(self.layout,DEFAULT_DDR)
        addr=self.layout.claim("active",0,64)
        plan.tma("load",0,0,addr,64)
        plan.tma("store",2,64,addr,64)
        self.assertEqual(plan.describe()[1]["waits"][0]["distance"],1)
        with self.assertRaises(ValueError):
            plan.tma("tcm",0,0,0,64)
        with self.assertRaises(ValueError):
            plan.tma("sideport",0,0,0x1dffc0,128)
