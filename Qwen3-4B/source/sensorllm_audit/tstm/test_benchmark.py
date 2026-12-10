"""Benchmark accounting and actual CPU gradient checks, without downloads."""
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from .benchmark import (adapter_snapshot,optimizer_update,representative_records,
                        summarize_candidates,token_statistics,update_batches,
                        validate_gradients,write_report,verify_encoder_batching)
from .benchmark import longest_classification_records
from .test_model import make_model,record


def clips():
    result=[]
    for dataset in ('berd','kdae'):
        for i in range(4):
            values=np.arange((10+i*3)*61,dtype=np.float32).reshape(-1,61)
            result.append({'id':f'{dataset}_{i}','dataset':dataset,'subject':f'{dataset}s{i}',
                'split':'test' if i==3 else 'train','values':values,'valid':np.ones_like(values,dtype=bool),
                'label':i,'channels':[f'ch{j}' for j in range(61)]})
    return result


class BenchmarkTests(unittest.TestCase):
    def test_train_only_balanced_deterministic_source(self):
        for phase in ('align','classify'):
            one,report=representative_records(clips(),phase,32,seed=17,window_points=8,min_points=5,max_points=10)
            two,again=representative_records(clips(),phase,32,seed=17,window_points=8,min_points=5,max_points=10)
            self.assertEqual(report['fingerprint'],again['fingerprint'])
            self.assertEqual(report['dataset_counts'],{'berd':16,'kdae':16})
            self.assertTrue(all(r['split']=='train' and not r['clip_id'].endswith('_3') for r in one))
            self.assertEqual(report['source_clip_count'],6)
            self.assertEqual([r['clip_id'] for r in one],[r['clip_id'] for r in two])

    def test_microbatches_preserve_exact_optimizer_examples(self):
        rows=list(range(128))
        for size in (4,8,16,32):
            group=update_batches(rows,2,32,size)
            self.assertEqual([r for batch in group for r in batch],list(range(64,96)))
            self.assertEqual(len(group),32//size)
        with self.assertRaises(ValueError):
            update_batches(rows,0,32,3)
        with self.assertRaises(ValueError):
            update_batches(rows,4,32,4)

    def test_longest_classification_selection_is_balanced_and_train_only(self):
        model=SimpleNamespace(token_count=lambda r:100*len(r['values'])+r['label'])
        rows=longest_classification_records(clips(),model,8,8)
        self.assertEqual(dict(Counter(r['dataset'] for r in rows)),{'berd':4,'kdae':4})
        self.assertTrue(all(r['split']=='train' and not r['clip_id'].endswith('_3') for r in rows))

    def test_full_forward_backward_update_and_restore(self):
        for phase in ('align','classify'):
            model=make_model()
            initial=adapter_snapshot(model)
            model.set_stage(phase)
            data=[{**record(), 'label':i%2} for i in range(8)]
            before=model.projector[0].weight.detach().clone()
            optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.002,weight_decay=0.)
            loss=optimizer_update(model,optimizer,data,0,2,8)
            self.assertTrue(np.isfinite(loss))
            self.assertFalse(torch.equal(before,model.projector[0].weight))
            validate_gradients(model)
            model.load_adapter(initial)
            self.assertTrue(torch.equal(before,model.projector[0].weight))
            for module in (model.backbone,model.lm_head,model.encoder):
                self.assertTrue(all(p.grad is None for p in module.parameters()))

    def test_frozen_gradient_violation_detected(self):
        model=make_model()
        frozen=next(model.backbone.parameters())
        frozen.grad=torch.ones_like(frozen)
        with self.assertRaisesRegex(AssertionError,'Frozen'):
            validate_gradients(model)

    def test_token_accounting_excludes_missing_and_padding(self):
        model=make_model()
        rows=[record(),record(True)]
        stats=token_statistics(model,rows)
        self.assertEqual(stats['answer_tokens'],[len(model.answer_ids(r)) for r in rows])
        for i,r in enumerate(rows):
            self.assertEqual(stats['input_tokens'][i],model.token_count(r)-1)
        model.set_stage('classify')
        stats=token_statistics(model,rows)
        self.assertEqual(stats['answer_tokens'],[0,0])

    def test_winner_respects_memory_and_status(self):
        def candidate(batch,speed,memory,status='ok'):
            return {'phase':'align','microbatch':batch,'grad_accum':32//batch,
                'checkpointing':False,'samples_per_second':speed,'peak_allocated_gib':memory-1,
                'peak_reserved_gib':memory,'status':status}
        results=[candidate(4,2.,30),candidate(8,3.,65),candidate(16,4.,75),candidate(32,9.,20,'oom')]
        self.assertEqual(summarize_candidates(results)['align']['microbatch'],8)
        self.assertEqual(summarize_candidates(results,20),{})
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'result.json'
            write_report(path,{'results':results})
            self.assertTrue(path.is_file())
            self.assertFalse(path.with_suffix('.json.tmp').exists())

    def test_variable_length_encoder_equivalence(self):
        from .test_model import Encoder
        class Batched(Encoder):
            def encode_many(self,windows):
                return [self(window) for window in windows]
        windows=[np.zeros((3,2)),np.array([[0.],[np.nan],[1.],[2.]])]
        report=verify_encoder_batching(Batched(),windows)
        self.assertTrue(report['passed'])
        self.assertTrue(all(r['max_abs_diff']==0 for r in report['windows']))
        class Wrong(Batched):
            def encode_many(self,windows):
                return [(x+1,mask) for x,mask in super().encode_many(windows)]
        with self.assertRaisesRegex(AssertionError,'equivalence'):
            verify_encoder_batching(Wrong(),windows)


if __name__=='__main__':
    unittest.main()
