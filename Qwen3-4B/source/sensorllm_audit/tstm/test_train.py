"""Model-free integration checks; these neither import Torch nor contact HPC."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
from .data import CLASSES, load_bundle
from .train import batches, bundle_signature, main, metrics, shuffled


def synthetic_bundle(root):
    metadata = dict(format=1, channels=[f'c{i}' for i in range(61)], classes=CLASSES,
                    ruleset='synthetic', sample_rate=10.0, grid_step_s=.1)
    clips = []
    for i, split in enumerate(('train', 'val', 'test')):
        values = np.arange(8 * 61, dtype=np.float32).reshape(8, 61) + i
        file = f'{i}.npz'
        np.savez(root / file, values=values, valid=np.isfinite(values), edges=np.arange(9) / 10.)
        clips.append(dict(id=str(i), dataset='berd', subject=f's{i}', split=split,
                          label=i, path=f'source{i}.csv', file=file))
    (root / 'metadata.json').write_text(json.dumps(metadata), encoding='utf8')
    (root / 'clips.json').write_text(json.dumps(clips), encoding='utf8')
    return metadata, clips


class TrainTests(unittest.TestCase):
    def test_stream_helpers(self):
        rows = list(range(19))
        shuffled_rows = list(shuffled(iter(rows), 42, 4))
        self.assertEqual(sorted(shuffled_rows), rows)
        self.assertEqual(shuffled_rows, list(shuffled(iter(rows), 42, 4)))
        self.assertEqual([len(b) for b in batches(rows, 4)], [4, 4, 4, 4, 3])

    def test_metrics(self):
        labels = np.arange(7)
        probs = np.eye(7)
        perfect = metrics(labels, probs)
        self.assertEqual(perfect['accuracy'], 1)
        self.assertEqual(perfect['macro_f1'], 1)
        wrong = metrics(labels, np.roll(probs, 1, axis=1))
        self.assertEqual(wrong['macro_f1'], 0)

    def test_signature_and_inspect(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            synthetic_bundle(root)
            meta, clips = load_bundle(root)
            signature = bundle_signature(meta, clips)
            self.assertEqual(signature, bundle_signature(meta, list(reversed(clips))))
            clips[0]['values'][0, 0] += 1
            self.assertNotEqual(signature, bundle_signature(meta, clips))
            out = io.StringIO()
            with patch.object(sys, 'argv', ['train', '--mode', 'inspect', '--dataset', 'berd', '--data', str(root)]), redirect_stdout(out):
                main()
            result = out.getvalue()
            self.assertIn('"channels": 61', result)
            self.assertIn('"question"', result)
            self.assertIn('"train": 1', result)

    def test_bundle_validation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, records = synthetic_bundle(root)
            records[0]['file'] = '../escape.npz'
            (root / 'clips.json').write_text(json.dumps(records), encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'escapes'):
                load_bundle(root)
            _, records = synthetic_bundle(root)
            values = np.zeros((8, 61), np.float32)
            values[0, 0] = np.nan
            np.savez(root / '0.npz', values=values, valid=np.ones_like(values, dtype=bool), edges=np.arange(9) / 10)
            with self.assertRaisesRegex(ValueError, 'mask'):
                load_bundle(root)


if __name__ == '__main__':
    unittest.main()
