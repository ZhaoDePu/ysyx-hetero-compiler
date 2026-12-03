import unittest
from tools.c27.waits import Command, Access, compile_waits, check_branches
from tools.c27.shortlist import select

class CompilerTests(unittest.TestCase):
    def test_dependence_distances_and_false_dependency(self):
        a=Access("sram",0x4000,64,True)
        b=Access("sram",0x4000,64,False)
        other=Access("sram",0x4400,64,True)
        c=[Command("a",0,(a,)),Command("other",0,(other,)),Command("b",2,(b,))]
        self.assertEqual(compile_waits(c)[-1].waits,((0,2),))

    def test_branch_and_forward_wait(self):
        a=Command("a",0,(),("b",))
        b=Command("b",1,())
        with self.assertRaises(ValueError): compile_waits([a,b])
        with self.assertRaises(ValueError): check_branches([[b],[]])

    def test_selector_uses_train_before_rank(self):
        self.assertEqual(select([9,9,8],10,3,{0}),[1,8,9])

    def test_join_waits_and_fence(self):
        a=Access("sram",0x4000,64,True)
        arms=[[Command("x",q,(a,))] for q in (0,0)]
        end=Command("use",1,(Access("sram",0x4010,64),))
        self.assertEqual(check_branches(arms,[end])[0][-1].waits,((0,1),))
        arms[1]=[Command("x",0,())]
        with self.assertRaisesRegex(ValueError,"incompatible"):
            check_branches(arms,[end])
        fan_in=[Command(str(i),i,(Access("ddr",i*64,64,True),)) for i in range(5)]
        barrier=Command("consumer",6,(Access("ddr",0,5*64),))
        self.assertEqual(compile_waits(fan_in+[barrier])[-1].fence,0x1f)

    def test_mpu_edges(self):
        from tools.c27.tile import footprint
        for src,dst,n in ((-1,0,1),(0,-1,1),(0,0,0),(511,0,2)):
            with self.assertRaises(ValueError):
                footprint("ld",src,dst,n)
