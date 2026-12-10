"""Cluster-side unit tests for the no-Qwen frozen-head ablation package."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .configs import BONES, DATASETS, SEEDS, make_jobs
from .run import report as run_report


class PlanTests(unittest.TestCase):
    def test_sixty_paired_fits(self):
        jobs = make_jobs()
        self.assertEqual(len(jobs), 60)
        self.assertEqual(len({j['id'] for j in jobs}), 60)
        groups = {}
        for j in jobs:
            self.assertEqual(j['arm'], 'frozen2')
            groups.setdefault((j['dataset'], j['bone']), set()).add(j['seed'])
        self.assertEqual(set(groups), {(ds, bone) for ds in DATASETS for bone in BONES})
        self.assertTrue(all(v == set(SEEDS) for v in groups.values()))

    def test_jobs_survive_json_round_trip(self):
        self.assertEqual(json.loads(json.dumps(make_jobs())), make_jobs())

    def test_report_mean_std_and_test_best(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for bone, score in (('region-aware', .40), ('stgcn-official', .45), ('sstgcn-2s', .43)):
                for seed in SEEDS:
                    for ds in DATASETS:
                        d = out / f'{ds}_{bone}_frozen2_s{seed}'; d.mkdir()
                        metric = dict(macro_f1=score + (seed - 42) * .002, accuracy=score)
                        row = dict(complete=True, job=dict(dataset=ds, bone=bone, arm='frozen2', seed=seed),
                                   val_selected_validation=dict(macro_f1=score + .1),
                                   val_selected_test=metric, test_peak=metric, final_epoch_test=metric,
                                   test_peak_epoch=1)
                        (d / 'result.json').write_text(json.dumps(row))
            s = run_report(out)
            self.assertEqual(s['completed'], 60)
            g = s['frozen2']['berd/stgcn-official']
            self.assertEqual(g['n'], 10)
            self.assertAlmostEqual(g['test_best_across_seeds'], .45 + 9 * .002, places=6)
            self.assertIsNotNone(g['val_selected_test']['std'])


class FeaturePinTests(unittest.TestCase):
    def test_head_splits_pins_sha_and_rejects_tampering(self):
        import hashlib

        def h(p):
            return hashlib.sha256(Path(p).read_bytes()).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            features = {}
            for split, n in (('train', 40), ('val', 10), ('test', 20)):
                pass
            def write_npz(path, dim):
                np.savez_compressed(path,
                                    train=np.random.RandomState(0).randn(40, dim).astype(np.float32),
                                    val=np.random.RandomState(1).randn(10, dim).astype(np.float32),
                                    test=np.random.RandomState(2).randn(20, dim).astype(np.float32))
            bone = root / 'berd_native_bone_stgcn-official_s42.npz'; write_npz(bone, 16)
            cnn = root / 'berd_cnn_w48do_s42.npz'; write_npz(cnn, 96)
            cache = root / 'berd.npz'
            np.savez_compressed(cache,
                                train_labels=np.zeros(40, np.int64),
                                val_labels=np.zeros(10, np.int64),
                                test_labels=np.zeros(20, np.int64))
            features[bone.name] = dict(path=str(bone), sha256=h(bone))
            features[cnn.name] = dict(path=str(cnn), sha256=h(cnn))
            manifest = dict(features=features, features_root=str(root), cnn_config='w48do',
                            caches=dict(berd=dict(path=str(cache), sha256=h(cache))))
            from .noqwen import head_splits
            splits = head_splits(manifest, root, 'berd', 'stgcn-official', 'w48do', 42)
            self.assertEqual(splits['train']['bone'].shape, (40, 16))
            self.assertEqual(splits['train']['cnn'].shape, (40, 96))
            self.assertEqual(len(splits['test']['labels']), 20)
            # tampering is fatal
            data = dict(np.load(bone)); data['train'] = data['train'] + 1.0
            np.savez_compressed(bone, **data)
            with self.assertRaises(ValueError):
                head_splits(manifest, root, 'berd', 'stgcn-official', 'w48do', 42)


try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None, 'Torch required for model tests')
class ModelTests(unittest.TestCase):
    def test_head2_gradients_reach_every_projection(self):
        from .configs import HEAD
        from .noqwen import Head2
        model = Head2([16, 96], HEAD)
        bone = torch.randn(8, 16); cnn = torch.randn(8, 96)
        out = model(bone, cnn)
        self.assertEqual(tuple(out.shape), (8, 7))
        torch.nn.functional.cross_entropy(out, torch.arange(8) % 7).backward()
        for name, ps in (('bone_projection', model.network.bone_projection.parameters()),
                         ('cnn_projection', model.network.cnn_projection.parameters()),
                         ('fusion', model.network.fusion.parameters())):
            total = sum(float(p.grad.abs().sum()) for p in ps if p.grad is not None)
            self.assertGreater(total, 0, name)


if __name__ == '__main__':
    unittest.main()
