import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from .classical_readouts import (canonical_probabilities, select_by_validation,
    validate_caches, verified_feature_path, sha256)
from .data import CLASSES
from .evaluate_classifier import pool_clip_probabilities


def fixture_caches():
    caches={}
    for split in ('train','val','test'):
        windows=[dict(clip_id=f'{split}{i}',label=i,dataset='berd',subject=f'{split}_subject',
                      split=split,start=0.,end=3.1) for i in range(7)]
        caches[split]=dict(features=np.zeros((7,4),dtype=np.float32),labels=np.arange(7),
                           windows=windows,split=split,provenance={'classes':CLASSES,'signature':'fixture'})
    return caches


class ClassicalTests(unittest.TestCase):
    def test_shapes_provenance_and_subject_split(self):
        caches=fixture_caches();validate_caches(caches,expected_dim=4)
        broken=copy.deepcopy(caches);broken['val']['features']=np.zeros((7,3),np.float32)
        with self.assertRaises(ValueError):validate_caches(broken,expected_dim=None)
        broken=copy.deepcopy(caches);broken['val']['windows'][0]['subject']='train_subject'
        with self.assertRaisesRegex(ValueError,'crosses'):validate_caches(broken,4)
        broken=copy.deepcopy(caches);broken['test']['provenance']['signature']='different'
        with self.assertRaisesRegex(ValueError,'provenance'):validate_caches(broken,4)
        broken=copy.deepcopy(caches);broken['train']['features']=broken['train']['features'].astype(np.float64)
        with self.assertRaises(ValueError):validate_caches(broken,4)

    def test_file_hash_and_path_integrity(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);file=root/'features.pt';file.write_bytes(b'original')
            entry=dict(path='features.pt',sha256=sha256(file))
            self.assertEqual(verified_feature_path(root,entry),file)
            file.write_bytes(b'mutated')
            with self.assertRaisesRegex(ValueError,'hash'):verified_feature_path(root,entry)
            with self.assertRaises(ValueError):verified_feature_path(root,dict(path='../outside.pt',sha256='unused'))

    def test_canonical_class_mapping_and_exact_clip_pool(self):
        class Estimator:
            classes_=np.array([3,0,6])
            def predict_proba(self,x):return np.array([[.1,.8,.1],[.3,.5,.2]])
        probabilities,pooling=canonical_probabilities(Estimator(),np.zeros((2,1)))
        np.testing.assert_allclose(probabilities[:,0],[.8,.5])
        self.assertTrue(np.all(probabilities[:,1]==0))
        rows=[dict(clip_id='clip',label=0),dict(clip_id='clip',label=0)]
        pooled=pool_clip_probabilities(rows,probabilities)
        self.assertEqual(pooled['accuracy'],1.)
        self.assertAlmostEqual(pooled['predictions'][0]['probabilities'][0],.65)
        self.assertEqual(pooled['predictions'][0]['n_windows'],2)

    def test_decision_softmax_explicitly_uncalibrated(self):
        class Estimator:
            classes_=np.array([0,3])
            def decision_function(self,x):return np.array([1000.,-1000.])
        p,method=canonical_probabilities(Estimator(),np.zeros((2,1)))
        self.assertIn('UNCALIBRATED',method)
        np.testing.assert_allclose(p.sum(1),1)
        self.assertEqual(p.argmax(1).tolist(),[3,0])

    def test_selection_ignores_test_scores(self):
        rows=[dict(id=0,family='a',status='ok',validation={'macro_f1':.3},test={'macro_f1':1.}),
              dict(id=1,family='a',status='ok',validation={'macro_f1':.4},test={'macro_f1':0.}),
              dict(id=2,family='b',status='ok',validation={'macro_f1':.2},test={'macro_f1':1.})]
        selected,winner=select_by_validation(rows)
        self.assertEqual(selected['a']['id'],1)
        self.assertEqual(winner['id'],1)
        for row in rows:row['test']['macro_f1']=1-row['test']['macro_f1']
        self.assertEqual(select_by_validation(rows)[1]['id'],1)


if __name__=='__main__':unittest.main()
