import math
import unittest

from tools.c28.decode import Publication, Visible, Top1, layout, architecture


class DecodeTests(unittest.TestCase):
    def test_top1_windows_endpoint_tie_nan(self):
        t = Top1()
        self.assertEqual(t.windows, ((0,65536),(65536,131072),(131072,196608),(196608,248320)))
        t.offer(3,51711,2.0)
        t.offer(2,65535,math.nan)
        t.offer(1,0,2.0)
        with self.assertRaises(ValueError):
            t.result()
        t.offer(0,65535,2.0)
        self.assertEqual(t.result(),(65535,2.0))
        with self.assertRaises(ValueError):
            Top1().offer(3,51712,1.0)

    def test_publish_requires_all_stores_and_success_irq(self):
        old = Visible(7,0,0,5,5)
        p = Publication(old,8,2,{1,2,3},draft_advance=2)
        p.retire(8,3)
        p.retire(8,1)
        with self.assertRaises(ValueError):
            p.publish(2)
        with self.assertRaises(ValueError):
            p.retire(7,2)
        p.retire(8,2)
        p.interrupt(8,True)
        self.assertEqual(p.publish(2),Visible(8,1,1,7,7))
        with self.assertRaises(ValueError):
            p.publish(2)

    def test_reject_leaves_old_then_prefix_replay(self):
        old = Visible(0,0,0,3,2)
        p = Publication(old,1,2,{1},draft_advance=None)
        p.retire(1,1)
        p.interrupt(1,True)
        with self.assertRaises(ValueError):
            p.publish(1)
        self.assertEqual(p.abort(),old)
        replay = Publication(old,2,1,{4},draft_advance=0)
        replay.retire(2,4)
        with self.assertRaises(ValueError):
            replay.interrupt(1,True)
        replay.interrupt(2,True)
        self.assertEqual(replay.publish(1),Visible(2,1,1,4,2))

    def test_fault_rejects_publish(self):
        p = Publication(Visible(1,0,0,0,None),2,1,{1})
        p.retire(2,1)
        p.interrupt(2,False)
        with self.assertRaises(ValueError):
            p.publish(1)

    def test_ddr_plan_aligned_disjoint_and_within_pool(self):
        plan = layout(1_064_295_744,18,6,32768,True)
        self.assertTrue(plan["fits"])
        regions = list(plan["regions"].values())
        self.assertTrue(all(start%64==0 and end%64==0 for start,end in regions))
        self.assertTrue(all(a[1] <= b[0] for a,b in zip(regions,regions[1:])))
        self.assertEqual(plan["regions"]["dn_1"][1]-plan["regions"]["dn_1"][0],18*1048576)
        self.assertEqual(plan["regions"]["conv_1"][1]-plan["regions"]["conv_1"][0],18*73728)
        self.assertFalse(layout(1_064_295_744,18,6,262144,True)["fits"])

    def test_reject_metadata_incompatible_head_dimension(self):
        with self.assertRaises(ValueError):
            architecture({"head_dim":99})

    def test_fault_irq_does_not_recycle_inflight_shadow(self):
        old = Visible(1,0,0,0,None)
        p = Publication(old,2,1,{1})
        p.interrupt(2,False)
        with self.assertRaises(ValueError):
            p.abort()
        self.assertEqual(p.abort(drain_confirmed=True),old)

    def test_traffic_per_delivered_token_charges_replay_and_draft_repair(self):
        from tools.c28.decode import traffic_per_token
        native = dict(weight_reads=10,state_reads=2,state_writes=2,kv_reads=1,kv_writes=1,
                      head_reads=20,head_window_writes=4)
        spec = dict(native,draft_reads=55,draft_writes=5,head_reads=20,
                    draft_repair_reads_per_token=3,draft_repair_writes_per_token=1)
        result = traffic_per_token(native,spec,2,.5,20,4)
        self.assertEqual(result["weights"]["read"],7.5)
        self.assertEqual(result["draft"]["read"],(55-20+2*3)/2)
        self.assertEqual(result["draft"]["write"],(5-4+2*1)/2)
