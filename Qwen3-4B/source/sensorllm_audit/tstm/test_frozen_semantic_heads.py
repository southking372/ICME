import unittest
import numpy as np
from .frozen_semantic_heads import MODES,build_head,blend
try:
 import torch
except ImportError:torch=None

@unittest.skipIf(torch is None,'torch unavailable locally')
class SemanticHeadTests(unittest.TestCase):
 def test_shapes_gradients_and_fixed_cnn(self):
  torch.set_num_threads(1)
  q=torch.randn(5,40);c=torch.randn(5,24);logits=torch.randn(5,7)
  before=logits.clone()
  for mode in MODES:
   model=build_head(mode,40,24,.3)
   model.eval();out=model(q,c,logits)
   self.assertEqual(tuple(out.shape),(5,7))
   if mode in ('residual','gated'):self.assertTrue(torch.equal(out,logits))
   self.assertTrue(torch.equal(blend(logits,out,0.),logits))
   torch.nn.functional.cross_entropy(out,torch.tensor([0,1,2,3,4])).backward()
   self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
   self.assertIsNone(logits.grad);self.assertTrue(torch.equal(logits,before))
   self.assertFalse(any('cnn' in k for k in model.state_dict()))
 def test_feature_dimensions(self):
  for dim in (122,7680):
   model=build_head('gated',dim,96,.5)
   out=model(torch.randn(2,dim),torch.randn(2,96),torch.randn(2,7))
   self.assertTrue(torch.isfinite(out).all())
if __name__=='__main__':unittest.main()
