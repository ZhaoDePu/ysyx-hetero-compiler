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

    def test_tma_footprint_and_vq_record(self):
        from firmware.gen2_npc.build import tma
        from tools.c27.waits import encode_firmware,tma_footprint
        base=0x40000000
        mpu={0:(base,base+512)}
        load=tma(base,0,0x4000,2)|(1<<114)|(192<<138)|(192<<186)
        store=tma(base,64,0x40c0,1)
        commands=[Command("ld",0,tma_footprint(0,load,mpu)),Command("st",2,tma_footprint(2,store,mpu))]
        self.assertEqual(compile_waits(commands)[1].waits,((0,1),))
        self.assertEqual(commands[0].accesses[0],Access("ddr",base,320))
        records=encode_firmware(commands,[load,store])
        self.assertEqual(len(records),128)
        self.assertEqual(int.from_bytes(records[96:100],"little"),2|8|64)
        self.assertEqual(int.from_bytes(records[100:104],"little"),1)

    def test_tma_rejects_unbound_and_oob_descriptors(self):
        from firmware.gen2_npc.build import tma
        from tools.c27.waits import tma_footprint
        base=0x40000000
        d=tma(base,0,0x4000,4)
        with self.assertRaisesRegex(ValueError,"binding"):
            tma_footprint(0,d|(1<<249),{0:(base,base+512)})
        with self.assertRaisesRegex(ValueError,"beyond MPU"):
            tma_footprint(0,d,{0:(base,base+192)})
        with self.assertRaisesRegex(ValueError,"valid mask"):
            tma_footprint(0,d|(1<<230),{0:(base,base+512)},ring_mask=64)
