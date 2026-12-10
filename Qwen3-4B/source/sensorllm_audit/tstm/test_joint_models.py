"""Actual upstream model gradient checks; run with JOINT_BONE_ROOT set."""
import os,unittest
from pathlib import Path
try:
 import torch
except ImportError:
 torch=None

@unittest.skipUnless(torch is not None,'Torch required')
class JointModelTests(unittest.TestCase):
 def test_upstream_branches_train_and_parameters_partition(self):
  root=Path(os.environ.get('JOINT_BONE_ROOT','/data0/haonan/ICME/ICME'))
  if not (root/'models.py').exists():self.skipTest('Upstream source root required')
  from .joint_models import build_joint
  torch.set_num_threads(2)
  cfg=dict(width=16,kernel=5,dilation=[1],thirds=True,lr=.003,dropout=.1)
  for dataset,n in [('berd',18),('kdae',19)]:
   for bone in ('region-aware','stgcn-official','sstgcn-2s'):
    for arm in ('skeleton','skeleton_cnn','skeleton_cnn_qwen'):
     with self.subTest(dataset=dataset,bone=bone,arm=arm):
      model=build_joint(bone,arm,cfg,n,dataset,root)
      x=torch.randn(2,3,64,n);raw=torch.randn(2,35,61)
      mask=torch.ones(2,35,dtype=torch.bool);q=torch.randn(2,2560)
      logits=model(x,raw,mask,q)
      self.assertEqual(tuple(logits.shape),(2,7))
      torch.nn.functional.cross_entropy(logits,torch.tensor([0,1])).backward()
      for name,params in model.gradient_groups().items():
       self.assertGreater(sum(float(p.grad.abs().sum()) for p in params if p.grad is not None),0,name)
      ids=[id(p) for g in model.parameter_groups() for p in g['params']]
      self.assertEqual(len(ids),len(set(ids)))
      self.assertEqual(set(ids),{id(p) for p in model.parameters()})
      if arm=='skeleton_cnn_qwen':
       # With identical network state, the auxiliary representation changes
       # gradients reaching the motion backbone, not just the final head.
       model.eval();model.zero_grad(set_to_none=True)
       model(x,raw,mask,q).sum().backward()
       p=next(p for p in model.skeleton_encoder.parameters() if p.grad is not None)
       first=p.grad.detach().clone();model.zero_grad(set_to_none=True)
       model(x,raw,mask,q+torch.randn_like(q)).sum().backward()
       self.assertFalse(torch.allclose(first,p.grad,atol=1e-9,rtol=1e-6))

if __name__=='__main__':unittest.main()
