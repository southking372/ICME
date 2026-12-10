"""Cluster-side unit tests for the frozen10 staged plan. Runs under the HPC env."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from .configs import (BONES, CNN_CANDIDATES, DATASETS, SEEDS_FUSION, SEEDS_SEARCH,
                      cnn_configs, make_jobs, select_cnn_config)
from .run import report as run_report


class PlanTests(unittest.TestCase):
    def test_two_hundred_predeclared_fits_with_ten_paired_seeds(self):
        jobs = make_jobs()
        self.assertEqual(len(jobs), 200)
        self.assertEqual(len({j['id'] for j in jobs}), 200)
        bones = [j for j in jobs if j['arm'] == 'bone_native']
        cnns = [j for j in jobs if j['arm'] == 'cnn_only']
        heads = [j for j in jobs if j['arm'] == 'frozen_head']
        self.assertEqual((len(bones), len(cnns), len(heads)), (60, 80, 60))
        for arm_rows, keyfn in ((bones, lambda j: (j['dataset'], j['bone'])),
                                (heads, lambda j: (j['dataset'], j['bone'])),
                                (cnns, lambda j: (j['dataset'], j['config']['name']))):
            groups = {}
            for j in arm_rows:
                groups.setdefault(keyfn(j), set()).add(j['seed'])
            self.assertTrue(all(v == set(SEEDS_FUSION) for v in groups.values()),
                            sorted(groups)[:3])
        self.assertEqual({j['bone'] for j in heads}, set(BONES))
        self.assertEqual({j['dataset'] for j in jobs}, set(DATASETS))

    def test_at_most_four_cnn_candidates_match_historical_declarations(self):
        configs = cnn_configs()
        self.assertLessEqual(len(configs), 4)
        from sensorllm_audit.tstm.strong_readout_search import CONFIGS as HISTORICAL
        table = {c['name']: c for c in HISTORICAL}
        for c in configs:
            self.assertEqual(c, table[c['name']], c['name'])
        self.assertEqual(tuple(c['name'] for c in configs), CNN_CANDIDATES)

    def test_cnn_selection_rule_uses_search_seeds_equal_weight_and_skips_incomplete(self):
        rows = []
        # w48do wins on equal-weight mean VAL over seeds 42-44 only.
        for seed, (v_berd, v_kdae) in enumerate([(.60, .55), (.58, .57), (.59, .56)], start=42):
            for ds, val in (('berd', v_berd), ('kdae', v_kdae)):
                rows.append(dict(complete=True, job=dict(arm='cnn_only', dataset=ds, seed=seed,
                                                         config=dict(name='w48do')),
                                 val_selected_validation=dict(macro_f1=val)))
        for seed, (v_berd, v_kdae) in enumerate([(.59, .54), (.58, .55), (.57, .55)], start=42):
            for ds, val in (('berd', v_berd), ('kdae', v_kdae)):
                rows.append(dict(complete=True, job=dict(arm='cnn_only', dataset=ds, seed=seed,
                                                         config=dict(name='w64')),
                                 val_selected_validation=dict(macro_f1=val)))
        # ignored: other arm, fusion seeds, incomplete rows, and a val-only-on-one-dataset config
        rows.append(dict(complete=True, job=dict(arm='cnn_only', dataset='berd', seed=50,
                                                 config=dict(name='k9')),
                         val_selected_validation=dict(macro_f1=.99)))
        rows.append(dict(complete=False, job=dict(arm='cnn_only', dataset='berd', seed=42,
                                                  config=dict(name='k9')),
                         val_selected_validation=dict(macro_f1=.99)))
        rows.append(dict(complete=True, job=dict(arm='bone_native', dataset='berd', seed=42,
                                                 config=dict(name='k9')),
                         val_selected_validation=dict(macro_f1=.99)))
        self.assertEqual(select_cnn_config(rows), 'w48do')
        self.assertIsNone(select_cnn_config([]))

    def test_report_groups_mean_std_test_best_and_primary_bone(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for bone, score in (('region-aware', .40), ('stgcn-official', .45), ('sstgcn-2s', .43)):
                for seed in SEEDS_FUSION:
                    for ds in DATASETS:
                        d = out / f'{ds}_{bone}_frozen_s{seed}'; d.mkdir()
                        metric = dict(macro_f1=score + (seed - 42) * .001, accuracy=score)
                        row = dict(complete=True, job=dict(dataset=ds, bone=bone, arm='frozen_head', seed=seed),
                                   val_selected_validation=dict(macro_f1=score + .1),
                                   val_selected_test=metric, test_peak=metric, final_epoch_test=metric,
                                   test_peak_epoch=1)
                        (d / 'result.json').write_text(json.dumps(row))
            s = run_report(out)
            self.assertEqual(s['completed'], 60)
            for ds in DATASETS:
                g = s['frozen_head'][f'{ds}/stgcn-official']
                self.assertEqual(g['n'], 10)
                self.assertAlmostEqual(g['val_selected_test']['mean'], .45, places=2)
                self.assertIsNotNone(g['val_selected_test']['std'])
                self.assertAlmostEqual(g['test_best_across_seeds'], .45 + 9 * .001, places=6)
            self.assertEqual(s['primary_bone_by_dataset'],
                             {ds: 'stgcn-official' for ds in DATASETS})


try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None, 'Torch required for model tests')
class ModelTests(unittest.TestCase):
    def test_raw_cnn_forward_backward_and_eval_determinism(self):
        from .branches import RawCNN
        config = dict(name='w48do', width=48, kernel=5, dilation=(1,), thirds=False, lr=.003, dropout=.2)
        model = RawCNN(config)
        raw = torch.randn(8, 50, 61); mask = torch.ones(8, 50, dtype=torch.bool)
        mask[:, 40:] = False
        model.network.train()
        logits = model.logits(raw, mask)
        self.assertEqual(tuple(logits.shape), (8, 7))
        torch.nn.functional.cross_entropy(logits, torch.arange(8) % 7).backward()
        grads = [p.grad for p in model.network.parameters() if p.requires_grad]
        self.assertTrue(all(g is not None and float(g.abs().sum()) > 0 for g in grads))
        model.network.eval()
        with torch.no_grad():
            a = model.pooled_vector(raw, mask); b = model.pooled_vector(raw, mask)
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(tuple(a.shape), (8, 96))
        self.assertTrue(torch.isfinite(a).all())

    def test_head_model_gradients_reach_every_projection(self):
        from .frozen import HeadModel
        from .configs import HEAD
        model = HeadModel([16, 96, 32], HEAD)
        bone = torch.randn(8, 16); cnn = torch.randn(8, 96); qwen = torch.randn(8, 32)
        out = model(bone, cnn, qwen)
        self.assertEqual(tuple(out.shape), (8, 7))
        torch.nn.functional.cross_entropy(out, torch.arange(8) % 7).backward()
        for name, ps in (('bone_projection', model.network.bone_projection.parameters()),
                         ('cnn_projection', model.network.cnn_projection.parameters()),
                         ('qwen_projection', model.network.qwen_projection.parameters()),
                         ('fusion', model.network.fusion.parameters())):
            total = sum(float(p.grad.abs().sum()) for p in ps if p.grad is not None)
            self.assertGreater(total, 0, name)

    def test_bone_encoder_head_stripping_is_strict(self):
        from .frozen import EXPECTED_HEAD_KEYS, ENCODER_PREFIX, load_bone_encoder
        from torch import nn

        class FakeSkeleton(nn.Module):
            """Mimics joint_models.SkeletonFeatures key layout per bone."""
            def __init__(self, model_name, num_nodes, dataset, bone_root, features_only):
                super().__init__()
                self.name = model_name
                self.network = nn.Module()
                self.network.backbone = nn.Linear(6, 4)
                if model_name == 'region-aware':
                    self.network.fc = nn.Identity() if features_only else nn.Linear(4, 7)
                elif model_name == 'stgcn-official':
                    self.network.network = nn.Module()
                    self.network.network.fcn = nn.Identity() if features_only else nn.Linear(4, 7)
                elif model_name == 'sstgcn-2s':
                    self.network.joint_stream = nn.Module(); self.network.joint_stream.fcn = nn.Identity() if features_only else nn.Linear(4, 7)
                    self.network.bone_stream = nn.Module(); self.network.bone_stream.fcn = nn.Identity() if features_only else nn.Linear(4, 7)
                else:
                    raise ValueError(model_name)
            def forward(self, x):
                return x

        def full_state(bone):
            native = FakeSkeleton(bone, 18, 'berd', 'unused', features_only=False)
            return {ENCODER_PREFIX + k: v for k, v in native.state_dict().items()}

        with mock.patch('sensorllm_audit.tstm.joint_models.SkeletonFeatures', FakeSkeleton):
            for bone in BONES:
                with tempfile.TemporaryDirectory() as tmp:
                    ckpt = Path(tmp) / 'val_best.pt'
                    torch.save(dict(model=full_state(bone), epoch=3), ckpt)
                    encoder, epoch = load_bone_encoder(bone, 18, 'berd', 'unused', ckpt)
                    self.assertEqual(epoch, 3)
                    with self.assertRaises(ValueError):
                        bad = full_state(bone)
                        bad.pop(ENCODER_PREFIX + sorted(EXPECTED_HEAD_KEYS[bone])[0])
                        torch.save(dict(model=bad), ckpt)
                        load_bone_encoder(bone, 18, 'berd', 'unused', ckpt)

    def test_standardization_fits_train_only(self):
        import numpy as np
        from .frozen import standardize
        feats = {'train': np.tile(np.array([[10., -4.]]), (30, 1)),
                 'val': np.zeros((5, 2), dtype=np.float32),
                 'test': np.ones((7, 2), dtype=np.float32)}
        out = standardize(feats)
        # train constant per column: mean 0 after scaling, zero-variance scale 1.
        self.assertAlmostEqual(float(out['train'].mean()), 0., places=6)
        self.assertAlmostEqual(float(abs(out['train']).mean()), 0., places=6)
        # val rows (0,0): ((0-10)/1, (0+4)/1) -> column means -10 and 4 -> overall -3.
        self.assertAlmostEqual(float(out['val'].mean()), -3., places=3)
        self.assertTrue(out['test'].shape == feats['test'].shape)


if __name__ == '__main__':
    unittest.main()
