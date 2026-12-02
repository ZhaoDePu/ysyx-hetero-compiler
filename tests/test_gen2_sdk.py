"""Bit encodings and portable schedule safety before any hardware submission."""
import struct
import unittest
import numpy as np

from firmware.gen2_npc import build
from sim.gen2_cycle_sim import verify
from tools import gen2_pack, vc_asm
from tools.c25.abi import STAGE0, capabilities


class Gen2Sdk(unittest.TestCase):
    def test_vc_fixed_words_and_flow(self):
        code,entries=vc_asm.assemble("@simple\nCONST s0 0x3f80\nLOOP 8\nROWLOAD v0 0 0\nAGAIN\nEND\n")
        self.assertEqual(code.hex(),"803f004808000050000000700000006000000000")
        self.assertEqual(vc_asm.assemble(vc_asm.disassemble(code,entries)),(code,entries))
        assert vc_asm.encode("MASK s3 1")==0xA3010000
        assert vc_asm.encode("ROWSTORE v2 1 7")==0x82008700
        assert vc_asm.encode("QSUM v4")==0x90400A00
        assert vc_asm.encode("LOAD v0 255")==0x100000ff
        assert vc_asm.encode("TOPK v0 s0 s1 s2 1")==0xC0012001
        for source in ("LOOP 2\nSKIPZ s0 2\nAGAIN\nLOOP 2\nAGAIN\nEND","LOOP 1\nEND","SKIPZ s1 99\nEND","AGAIN\nEND","ROWSTORE s1 0 0\nEND"):
            with self.assertRaises(ValueError):
                vc_asm.assemble("@main\n"+source)

    def test_tlv_required_and_geometry(self):
        packed=struct.pack("<10I",*STAGE0)
        self.assertEqual(capabilities(packed)["queues"],7)
        with self.assertRaises(ValueError):
            capabilities(packed[:-1])
        wrong=bytearray(packed)
        wrong[24]=3
        with self.assertRaises(ValueError):
            capabilities(wrong)

    def test_pack_all_bits_and_fold(self):
        for bits in (2,4,6,8):
            raw=(np.arange(64,dtype=np.uint8)%(1<<bits))
            np.testing.assert_equal(gen2_pack.unpack(gen2_pack.pack(raw,bits),bits),raw)
        c=np.arange(16*32,dtype=np.uint16).reshape(16,32)%16
        p=gen2_pack.native_panels(c,1,32,2,8)
        self.assertEqual(p.shape,(4,2,64))
        for j in range(4):
            for i in range(2):
                inline=gen2_pack.unpack(p[j,i,:32],4).reshape(16,4)
                np.testing.assert_equal(inline,c[:,(j*2+i)*4:(j*2+i+1)*4])
        with self.assertRaises(ValueError):
            gen2_pack.native_panels(c,1,32,2,9)
        with self.assertRaises(ValueError):
            gen2_pack.decoded(np.array([3]),4)

    def test_fp6_lossless_only(self):
        x=np.full((1,32),31,np.uint8)
        q,e=gen2_pack.e3m2_to_int8(x,np.array([127],np.uint8))
        self.assertEqual((q[0,0],e[0]),(112,125))
        q,e=gen2_pack.e3m2_to_int8(np.full((1,32),12,dtype=np.uint8),np.array([0],np.uint8))
        self.assertEqual((q[0,0],e[0]),(1,0))
        x[0,0]=1
        with self.assertRaises(ValueError):
            gen2_pack.e3m2_to_int8(x,np.array([127],np.uint8))

    def test_rv32e_and_descriptor_checks(self):
        build.audit(struct.pack("<I",0x00100073))
        for w in (0x030888b3,0x00000813,0x1,0x53):
            with self.assertRaises(ValueError):
                build.audit(struct.pack("<I",w))
        self.assertEqual(build.tma(0x800000000,64,0x80000,1)&((1<<48)-1),0x800000000)
        with self.assertRaises(ValueError):
            build.tma((1<<48)-64,0,0x80000,2)
        with self.assertRaises(ValueError):
            build.tma(0,0,0x3000,1)

    def test_interleaving(self):
        verify()
