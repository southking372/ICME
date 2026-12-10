import unittest
from unittest.mock import patch
import numpy as np
from . import joint_data as j

class JointDataTests(unittest.TestCase):
 def test_path_identity_is_platform_independent(self):
  self.assertEqual(j.clip_identity('berd','a/b.csv'),j.clip_identity('berd','a\\b.csv'))
  self.assertNotEqual(j.clip_identity('berd','a/b.csv'),j.clip_identity('kdae','a/b.csv'))

 def test_train_only_scaling_and_exact_split_order(self):
  try:import sklearn
  except ImportError:self.skipTest('sklearn unavailable')
  clips=[];caches={};skeleton={}
  for split,number in [('train',2.),('val',200.),('test',400.)]:
   cid=split
   clips.append(dict(id=cid,dataset='berd',split=split,label=1,subject=split,
     values=np.array([[number],[number+2]],np.float32),valid=np.ones((2,1),bool)))
   caches[split]=dict(features=np.array([[number,number+2],[number+2,number+4]],np.float32),windows=[dict(clip_id=cid),dict(clip_id=cid)])
   skeleton[cid]=np.ones((3,64,18),np.float32)
  with patch.object(j,'load_bundle',return_value=({'classes':['a'],'channels':['x']},clips)),patch.object(j,'load_features',return_value=(caches,{})),patch.object(j,'validate_windows'),patch.object(j,'align_skeletons',return_value=(skeleton,{})),patch.object(j,'bundle_signature',return_value='fake'):
   arrays,report=j.prepare('berd','root','bundle','features')
  self.assertEqual(report['normalization']['raw_mean'],[3.])
  np.testing.assert_array_equal(arrays['train_raw'][:,:,0],[[-1.,1.]])
  self.assertGreater(float(arrays['val_qwen_mean'][0,0]),100)
  np.testing.assert_array_equal(arrays['test_clip_ids'],['test'])
  self.assertEqual(arrays['train_skeleton'].shape,(1,3,64,18))
  self.assertTrue(arrays['train_mask'].all())

if __name__=='__main__':unittest.main()
