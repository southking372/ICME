"""Tests for variable-window, ordered clip-level Qwen pooling."""
import unittest
import numpy as np
from .kdae_frozen_cache import pool_windows
class PoolTests(unittest.TestCase):
 def test_mean_order_and_empty_third(self):
  x=np.array([[1.,2.],[9.,10.]],dtype=np.float32)
  w=[dict(clip_id='a',start=0.,end=1.),dict(clip_id='a',start=8.,end=9.)]
  m,t=pool_windows(x,w,['a'],[9.])
  np.testing.assert_allclose(m,[[5,6]])
  np.testing.assert_allclose(t[0,:2],[1,2]);np.testing.assert_allclose(t[0,-2:],[9,10])
  self.assertTrue(np.isfinite(t).all());self.assertEqual(t.shape,(1,6))
  # Window arrival order cannot change temporal ordering or averaging.
  mm,tt=pool_windows(x[::-1],w[::-1],['a'],[9.])
  np.testing.assert_array_equal(m,mm);np.testing.assert_array_equal(t,tt)
 def test_identity_mismatch(self):
  with self.assertRaises(ValueError):pool_windows(np.ones((1,2)),[dict(clip_id='a',start=0,end=1)],['b'],[1])
if __name__=='__main__':unittest.main()
