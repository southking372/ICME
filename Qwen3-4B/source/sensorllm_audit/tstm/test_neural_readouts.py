import copy
import importlib.util
import unittest
import numpy as np
from .data import CLASSES,classification_windows
from .train import bundle_signature
from .neural_readouts import (ARMS,build_model,match_raw_windows,normalize_raw,raw_statistics,window_statistics,select_arm_validation)


def fixture():
    metadata=dict(channels=[f'c{i}' for i in range(61)],classes=CLASSES,ruleset='fixture')
    clips=[]
    for index,split in enumerate(('train','val','test')):
        values=np.tile(np.arange(6,dtype=np.float32)[:,None],(1,61))+index*100
        clips.append(dict(id=str(index),dataset='berd',subject=f's{index}',split=split,label=0,
                          values=values,valid=np.ones_like(values,dtype=bool)))
    provenance=dict(signature=bundle_signature(metadata,clips),channels=metadata['channels'],classes=CLASSES,
                    ruleset='fixture',window_points=4,stride=2)
    caches={split:dict(provenance=provenance,windows=classification_windows([c for c in clips if c['split']==split],4,2))
            for split in ('train','val','test')}
    return metadata,clips,caches


class NeuralTests(unittest.TestCase):
    def test_overall_arm_uses_validation_seed_mean_only(self):
        rows=[dict(arm='a',best_validation={'macro_f1':v},test={'macro_f1':0.}) for v in (.3,.5,.4)]
        rows += [dict(arm='b',best_validation={'macro_f1':v},test={'macro_f1':1.}) for v in (.3,.3,.3)]
        winner,means=select_arm_validation(rows,['a','b'])
        self.assertEqual(winner,'a')
        self.assertAlmostEqual(means['a'],.4)

    def test_window_identity_order_and_provenance(self):
        meta,clips,caches=fixture();_,matched=match_raw_windows(meta,clips,caches)
        self.assertEqual(matched['train']['values'].shape,(2,4,61))
        bad=copy.deepcopy(caches);bad['train']['windows'].reverse()
        with self.assertRaisesRegex(ValueError,'order'):match_raw_windows(meta,clips,bad)
        bad=copy.deepcopy(caches);bad['val']['windows'][0]['label']=1
        with self.assertRaises(ValueError):match_raw_windows(meta,clips,bad)
        bad=copy.deepcopy(clips);bad[-1]['values'][0,0]+=1
        with self.assertRaisesRegex(ValueError,'provenance'):match_raw_windows(meta,bad,caches)

    def test_train_only_original_observations_and_missing_masks(self):
        _,clips,_=fixture();mean,scale=raw_statistics(clips)
        np.testing.assert_allclose(mean,2.5)
        np.testing.assert_allclose(scale,np.std(np.arange(6)),rtol=1e-6)
        clips[-1]['values']*=10000
        np.testing.assert_array_equal(raw_statistics(clips)[0],mean)
        values=np.array([[[2.,3.],[4.,5.],[np.nan,np.nan]]],np.float32)
        valid=np.isfinite(values)
        z,mask=normalize_raw(values,valid,np.array([3.,4.]),np.ones(2))
        np.testing.assert_array_equal(mask,[[True,True,False]])
        np.testing.assert_array_equal(z[0,-1],[0,0])
        np.testing.assert_allclose(window_statistics(values,valid),[[3,4,1,1]])

    @unittest.skipUnless(importlib.util.find_spec('torch') is not None,'Torch unavailable locally')
    def test_all_arm_forward_backward_and_matched_capacity(self):
        import torch
        torch.set_num_threads(1)
        models={arm:build_model(arm) for arm in ARMS}
        q=torch.randn(3,2560);raw=torch.randn(3,32,61);mask=torch.ones(3,32,dtype=torch.bool)
        stats=torch.randn(3,122)
        for arm,model in models.items():
            logits=model(q,raw,mask,stats)
            self.assertEqual(tuple(logits.shape),(3,7))
            logits.square().mean().backward()
            self.assertTrue(all(p.grad is not None for p in model.parameters()))
        counts={arm:sum(p.numel() for p in model.parameters()) for arm,model in models.items()}
        self.assertLess(abs(counts['fusion']-counts['raw_plus_raw_mlp'])/counts['fusion'],.02)


if __name__=='__main__':unittest.main()
