import unittest
import numpy as np
from tools.c26.reference import recurrent, kv8, State

class TestQwen35(unittest.TestCase):
    def test_delta_decay_precedes_memory(self):
        s=np.ones((1,2,2),dtype=np.float32)
        q=k=np.array([[1.,0.]],dtype=np.float32)
        v=np.array([[3.,5.]],dtype=np.float32)
        got,out=recurrent(s,q,k,v,np.array([.25],np.float32),np.array([.5],np.float32))
        np.testing.assert_array_equal(got, [[[1.625,2.625],[.25,.25]]])
        np.testing.assert_array_equal(out, [[1.625,2.625]])

    def test_zero_kv(self):
        self.assertEqual(float(kv8(np.zeros((2,256), np.float32)).sum()),0)

    def test_restore_discards_uncommitted_kv_and_row(self):
        s=State()
        s.pos=1
        s.linear["x"]=(np.array([1]),np.array([2]))
        s.kv["a"]=[(3,4)]
        cut=s.snapshot()
        s.linear["x"]=(np.array([5]),np.array([6]))
        s.kv["a"].append((7,8))
        s.kv["b"]=[(9,10)]
        s.pos=2
        s.restore(cut)
        self.assertEqual(s.pos,1)
        np.testing.assert_array_equal(s.linear["x"][1],[2])
        self.assertEqual(s.kv,{"a":[(3,4)]})
