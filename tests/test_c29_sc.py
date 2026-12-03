import unittest

from tools.c28.plan import DEFAULT_DDR, Layout
from tools.c29.sc_plan import ProjectionPlan, schedule
from tools.c29.sc_vectors import desc


class C29ScTests(unittest.TestCase):
    def test_tc_can_write_only_reserved_bank3_region(self):
        p=ProjectionPlan(Layout.load(),DEFAULT_DDR)
        base=0x1e0000
        p.tc("lanes",desc(1,64))
        p.reduce("reduce",base,32)
        cmd=p.describe()
        self.assertEqual(cmd[0]["accesses"][-1]["bank"],3)
        self.assertEqual(cmd[1]["waits"],[{"queue":"TC","distance":1}])
        for address in (0x1c0000,0x19ffff,0x0c8000):
            value=int.from_bytes(desc(1,64),"little") & ~(((1<<22)-1)<<88)
            with self.assertRaises(ValueError):
                p.tc("error",(value | (address<<88)).to_bytes(32,"little"))

    def test_batched_real_qkv_commands(self):
        w4=schedule(None,None,1)
        self.assertEqual(w4["tc_jobs"],6144)
        self.assertEqual(w4["sc_jobs"],192)
        self.assertEqual(w4["total_pushes"],7140)
        self.assertLessEqual(w4["max_batch_pushes"],237)
        mx=schedule(None,None,2)
        self.assertEqual(mx["tc_jobs"],12288)
        self.assertEqual(mx["sc_jobs"],192)
        self.assertLessEqual(mx["max_batch_pushes"],237)
