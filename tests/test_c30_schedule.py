
import struct
import unittest

import numpy as np

from tools.c30.pack import BASE, layout, pool, record_chunk
from tools.c30.schedule import AUDIT, OUT, image, programs, transfer


class Gen21Schedule(unittest.TestCase):
    def manifest(self, fmt, tiles, k=2048):
        g = 64 if fmt==1 else 32
        groups = k//g
        record = g*16+128
        hi = 4096+tiles*groups*record
        return dict(schema="C30Gen21Dense/1",physical_base=BASE,format=fmt,bytes=hi,
                    contexts=[pool("2B",hi,128)],matrices={"qkv":dict(
                        rows=tiles*32,cols=k,group=g,groups=groups,offset=4096,end=hi,dense_record_bytes=record)})

    def test_native_record_preserves_b_lanes_and_scale_words(self):
        a = np.arange(16*32,dtype=np.int32).reshape(1,32,16).astype(np.uint8)
        scales = np.arange(32,dtype="<u2").reshape(1,32)+31
        zeros = (np.arange(32,dtype=np.uint8)%16).reshape(1,32)
        first = record_chunk(a,scales,zeros,32)[0,0]
        self.assertEqual(first[:64].tobytes(),b"".join(
            a[0,:16,pos:pos+2].tobytes() for pos in (0,2)))
        self.assertEqual(first[256:320].tobytes()[:32],a[0,16:,0:2].tobytes())
        self.assertEqual(first[512:528].tolist(),list(range(16,256,34))*2)
        self.assertEqual(first[576:640].tobytes(),scales.tobytes())

    def test_schedule_uses_real_wire_codes_and_bounds_tcm(self):
        for fmt,wire in ((1,2),(2,3)):
            all_chunks = list(programs(self.manifest(fmt,192),"qkv",128))
            self.assertEqual([a for a,b,_ in all_chunks],[0,59,118,177])
            self.assertEqual(all_chunks[-1][1],192)
            for lo,hi,cmds in all_chunks:
                self.assertEqual(len(cmds),(hi-lo)*4+2)
                code, audit = image(cmds,bytes.fromhex("73001000"))
                self.assertLessEqual(len(code),16384)
                _, count, flags = struct.unpack_from("<III",code,1024)
                self.assertLessEqual(count,AUDIT)
                self.assertEqual(flags,0)
                self.assertEqual([x["queue"] for x in audit[:5]],[0,0,0,0,3])
                for j, row in zip(cmds,audit):
                    if row["queue"]==3:
                        self.assertEqual((j.descriptor>>118)&63,wire*9)
                        self.assertEqual((j.descriptor>>158)&31,31)
                        self.assertEqual((j.descriptor>>110)&31,1)
                        self.assertGreaterEqual(int(row["footprint"][-1]["start"]),OUT)
                        self.assertTrue(row["waits"])
                self.assertIn((3,1),audit[-1]["waits"])

    def test_long_k_uses_more_than_one_weight_superblock(self):
        chunks = list(programs(self.manifest(1,96,k=6144),"qkv",128))
        self.assertEqual([(a,b) for a,b,_ in chunks],[(0,47),(47,94),(94,96)])
        for lo,hi,jobs in chunks:
            self.assertEqual(len(jobs),(hi-lo)*5+2)
            self.assertEqual([j.logical_bytes for j in jobs[1:3]],[65536,45056])
            code, _ = image(jobs,bytes.fromhex("73001000"))
            self.assertLessEqual(len(code),16384)

    def test_boundary_validation(self):
        with self.assertRaises(ValueError):
            layout(257,64,1)
        with self.assertRaises(ValueError):
            transfer("bad",0,BASE,0x80000,128,2,64,128)
        with self.assertRaises(ValueError):
            image([],b"")
        m = self.manifest(1,1)
        m["matrices"]["qkv"]["end"] -= 64
        with self.assertRaises(ValueError):
            list(programs(m,"qkv",128))


if __name__=="__main__":
    unittest.main()
