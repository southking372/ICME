"""Frozen-feature cache/readout contracts using CPU-only tiny backbones."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from .frozen_readout import (classifier_hash,extract_features,freeze_except_head,
                             head_update,score_features)
from .test_model import make_model,record


def rows():
    result=[]
    for i in range(4):
        row={**record(bool(i%2)),'clip_id':f'clip{i//2}','label':i//2,
            'dataset':'berd','subject':f's{i//2}','split':'train',
            'start':0.,'end':.2}
        row['valid']=np.isfinite(np.asarray(row['values'],dtype=float))
        result.append(row)
    return result


class FrozenReadoutTests(unittest.TestCase):
    def test_cached_features_head_output_matches_full_model(self):
        model=make_model()
        model.set_stage('classify')
        model.requires_grad_(False)
        model.eval()
        records=rows()
        with torch.no_grad():
            full=model(records)
        with TemporaryDirectory() as temporary:
            path=Path(temporary)/'features.pt'
            cache=extract_features(model,records,2,path,{'alignment_sha256':'synthetic'},'train')
            self.assertEqual(cache['features'].dtype,torch.float32)
            self.assertEqual(cache['features'].device.type,'cpu')
            self.assertTrue(torch.allclose(model.classifier(cache['features']),full,atol=1e-5))
            self.assertTrue(path.is_file())
            self.assertFalse(path.with_suffix('.pt.tmp').exists())
            self.assertEqual(cache['labels'].tolist(),[0,0,1,1])
            self.assertEqual(len(cache['valid_sensor_masks']),4)

    def test_only_head_changes_and_classifier_restore_is_exact(self):
        model=make_model()
        model.set_stage('classify')
        freeze_except_head(model)
        self.assertFalse(model.backbone.training)
        self.assertFalse(any(p.requires_grad for p in model.projector.parameters()))
        initial={k:v.detach().clone() for k,v in model.classifier.state_dict().items()}
        initial_hash=classifier_hash(model.classifier)
        frozen={k:v.detach().clone() for k,v in model.projector.state_dict().items()}
        features=torch.randn(8,4)
        labels=torch.tensor([0,1,0,1,0,1,0,1])
        optimizer=torch.optim.AdamW(model.classifier.parameters(),lr=.002,weight_decay=0.)
        model.classifier.train()
        loss,norm=head_update(model.classifier,optimizer,features,labels,[[0,1],[2,3],[4,5],[6,7]],None,'cpu')
        self.assertGreater(loss,0)
        self.assertGreater(norm,0)
        self.assertNotEqual(initial_hash,classifier_hash(model.classifier))
        self.assertTrue(all(torch.equal(v,model.projector.state_dict()[k]) for k,v in frozen.items()))
        self.assertTrue(all(p.grad is None for p in model.backbone.parameters()))
        model.classifier.load_state_dict(initial)
        self.assertEqual(initial_hash,classifier_hash(model.classifier))

    def test_clip_pooling_from_cached_features(self):
        model=make_model()
        model.set_stage('classify')
        model.eval()
        records=rows()
        with TemporaryDirectory() as temporary:
            cache=extract_features(model,records,4,Path(temporary)/'cache.pt',{},'val')
            scored=score_features(model.classifier,cache,'cpu',batch_size=2)
        self.assertEqual(scored['n_clips'],2)
        self.assertEqual(scored['n_windows'],4)
        self.assertEqual([p['n_windows'] for p in scored['predictions']],[2,2])
        self.assertEqual(len(scored['per_class_f1']),7)

    def test_overlength_features_fail_before_model_forward(self):
        model=make_model()
        model.set_stage('classify')
        model.max_length=5
        with TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError,'context'):
                extract_features(model,rows(),2,Path(temporary)/'cache.pt',{},'train')


if __name__=='__main__':
    unittest.main()
