"""Regression for compact layout, macro bounds and independent golden vectors."""
from dataclasses import replace
import unittest

import numpy as np

from tools.c42.macro import HEADER, RECORD, emit_proposal, program, validate
from tools.c42.vectors import data, check, HI
from tools.c42.wimage import compact, HEAD


def example_manifest():
    weights = {HEAD: dict(n=248320, k=1024, weight_offset=0, meta_offset=0)}
    for i in range(24):
        prefix = f"model.language_model.layers.{i}."
        inputs = (
            ("self_attn", ("q_proj","k_proj","v_proj","o_proj"))
            if i % 4 == 3 else
            ("linear_attn", ("in_proj_qkv","in_proj_z","in_proj_b","in_proj_a","out_proj"))
        )
        for family, names in (inputs, ("mlp", ("gate_proj","up_proj","down_proj"))):
            for name in names:
                weights[prefix+family+"."+name+".weight"] = dict(
                    n=32, k=256, weight_offset=4096*len(weights), meta_offset=40*len(weights))
    return {"matrices":weights}


class Gen3Test(unittest.TestCase):
    def test_padding_is_removed_and_scales_follow_weight_lanes(self):
        native = np.zeros((2,4,1152),np.uint8)
        for nt in range(2):
            for g in range(4):
                for half in range(2):
                    value = 1+nt*8+g*2+half
                    native[nt,g,half*512:(half+1)*512]=value
                    native[nt,g,1088+half*32:1120+half*32]=value+16
                    native[nt,g,1024+half*8:1032+half*8]=value+32
        w,meta=compact(native,48,256)
        self.assertEqual(w[:, :, 0].tolist(), [[1,3,5,7],[2,4,6,8],[9,11,13,15]])
        np.testing.assert_array_equal(meta[:,:,0],w[:,:,0]+16)
        np.testing.assert_array_equal(meta[:,:,39],w[:,:,0]+32)
        self.assertEqual(w.nbytes + meta.nbytes, 3*4*(512+40))
        with self.assertRaises(ValueError):
            compact(b"", 48, 192)

    def test_macro_rejects_unpublished_wire_and_forward_reference(self):
        manifest=example_manifest()
        plan=program(manifest,4)
        self.assertEqual(len(plan),279)
        self.assertEqual(len(program(manifest,1,False)),303)
        with self.assertRaisesRegex(ValueError,"unpublished"):
            emit_proposal(plan,manifest,"abi-final")
        image,desc=emit_proposal(plan,manifest,"c42-proposal")
        self.assertEqual(RECORD.size,32)
        self.assertLessEqual(len(image),16384)
        pointer_at=HEADER.unpack_from(image)[5]
        self.assertEqual(pointer_at,64+32*279)
        self.assertEqual(desc["tcm_plan_bytes"],len(image))
        bad=plan.copy()
        bad[1]=replace(bad[1],waits=(4,))
        with self.assertRaisesRegex(ValueError,"forward"):
            validate(bad,manifest["matrices"])

    def test_dne_and_scale_saturation(self):
        doc=data()
        check(doc)
        dne={x["label"]:x for x in doc["dne"]}
        self.assertEqual(dne["negative-zero"]["committed"],[0x80000000]*128)
        self.assertEqual(dne["subnormal"]["committed"][:3],[1,0x007fffff,0x80000001])
        self.assertEqual(dne["epoch-or-B-reject"]["committed"],[0x7fa12345]*128)
        self.assertEqual(doc["scale_fold_counterexample"]["ordered"],HI-10)
        self.assertEqual(doc["scale_fold_counterexample"]["reassociated"],HI)
