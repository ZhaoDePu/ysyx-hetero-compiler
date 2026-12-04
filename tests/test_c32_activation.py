
import ctypes as ct
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np


class ActivationTests(unittest.TestCase):
    def test_mathematical_layout_matches_c29(self):
        with tempfile.TemporaryDirectory() as tmp:
            so=Path(tmp)/"act.so"
            subprocess.run(["cc","-std=c99","-O2","-Wall","-Wextra","-Werror","-shared","-fPIC",
                "-Iruntime","-Itools/c25","tools/c32/activation.c","tools/c29/sc_ref.c",
                "runtime/p22_contract/p22_vc.c","-lm","-o",str(so)],check=True)
            lib=ct.CDLL(str(so))
            p=ct.c_void_p
            lib.c29_activation.argtypes=[p,p,ct.c_uint]
            lib.c29_activation.restype=ct.c_uint16
            lib.c32_pack.argtypes=[p,p,p]
            lib.c32_pack.restype=ct.c_int
            rng=np.random.default_rng(32)
            for x in [np.zeros(64,np.float32),np.full(64,1.,np.float32),
                      np.resize(np.array([0.,-0.,32768.,-32768.,2**-17,-2**-17,64.,-64.],
                                          np.float32),64)]+[
                       (rng.standard_normal(64)*scale).astype(np.float32)
                       for scale in (2**-20,2**-16,2**-9,.5,1.,64.,3000.,32768.) for _ in range(20)]:
                packed=np.full((8,16),0xCAFEBABE,np.uint32)
                code=np.empty(64,np.int8)
                scale=ct.c_uint32(0)
                expected=lib.c29_activation(x.ctypes.data,code.ctypes.data,64)
                self.assertEqual(lib.c32_pack(x.ctypes.data,packed.ctypes.data,ct.byref(scale)),0)
                np.testing.assert_array_equal(packed.view(np.int8)[:,:8],code.reshape(8,8))
                self.assertTrue((packed[:,2:]==0xCAFEBABE).all())
                self.assertEqual(scale.value,expected)
            x[-1]=np.nan
            self.assertNotEqual(lib.c32_pack(x.ctypes.data,packed.ctypes.data,ct.byref(scale)),0)


if __name__=="__main__":
    unittest.main()
