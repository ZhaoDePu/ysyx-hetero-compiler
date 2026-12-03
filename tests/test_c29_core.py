import unittest
import numpy as np

from tools.c29.gen21_vectors import mac
from tools.c29.ps_trace import candidates
from tools.c29.weights import native_chunk
from tools.gen2_pack import native_panels,unpack


class C29CandidateTests(unittest.TestCase):
    def test_dense_matches_frozen_pair(self):
        rng=np.random.default_rng(29)
        raw=rng.integers(0,256,(2,32,32),dtype=np.uint8)
        scale=np.full((2,32),0x3c00,dtype="<u2")
        zp=np.frombuffer(bytes(range(16))*4,dtype=np.uint8).reshape(2,32)
        frozen,_=native_chunk(raw,scale,zp,32,64)
        dense,n= native_chunk(raw,scale,zp,32,64,True)
        self.assertEqual(n,1024)
        self.assertEqual(frozen[0,0,:2048].reshape(32,64)[:,:32].tobytes(),dense[0,0,:1024].tobytes())
        self.assertEqual(frozen[0,0,2048:].tobytes(),dense[0,0,1024:].tobytes())
        for i in range(2):
            data=unpack(raw[0,i*16:(i+1)*16],4)
            self.assertEqual(frozen[0,0,i*1024:(i+1)*1024].tobytes(),native_panels(data,1,64,2,1).tobytes())

    def test_top1_frame_index_and_nan(self):
        import struct
        logits=np.zeros(248320,np.float32)
        logits[0:65536]=np.nan
        logits[65536+8]=9
        logits[248319]=9
        blob=candidates(logits)
        self.assertEqual(len(blob),4*64)
        self.assertEqual(struct.unpack_from("<IH",blob),(0xff800000,65535))
        self.assertEqual(struct.unpack_from("<fH",blob,64),(9,8))
        self.assertEqual(struct.unpack_from("<fH",blob,192),(9,248319-3*65536))

    def test_distinct_numerical_clip_and_recovery(self):
        # Arithmetic saturation is sticky, but the next negative term
        # can move the accumulator back inside the s48 interval.
        hi=(1<<47)-1
        result,sticky=mac(hi-1,1,1,-3,0,0)
        self.assertEqual((result,sticky),(hi,1))
        self.assertEqual(mac(result,-1,1,-3,0,sticky),(hi-8,1))
        self.assertEqual(mac(-77,1,1,-49,0,0),(hi,1))
