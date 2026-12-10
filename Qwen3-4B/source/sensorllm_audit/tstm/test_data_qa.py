import json
from pathlib import Path
import unittest
import numpy as np
from .data import classification_windows, instance_normalize, validate_rows
from .qa import iter_alignment, make_qa, trend_segments
from .smoke_manifest import select_smoke_rows


class DataQATests(unittest.TestCase):
    def test_smoke_selection(self):
        rows = [dict(dataset=d, subject=f's{i}', path=f'{d}/{i}.csv',
                     label=i, split='train' if i < 3 else 'test')
                for d in ('berd', 'kdae') for i in range(4)]
        selected = select_smoke_rows(rows)
        self.assertEqual(len(selected), 8)
        self.assertEqual(selected, select_smoke_rows(list(reversed(rows))))
        for d in ('berd', 'kdae'):
            items = [x for x in selected if x['dataset'] == d]
            self.assertEqual([x['split'] for x in items], ['train', 'train', 'val', 'test'])
            self.assertEqual(len({x['subject'] for x in items}), 4)
            self.assertEqual(items[2]['source_split'], 'train')

    def test_normalization(self):
        x = np.array([[1., np.nan, 4], [2, np.nan, 4], [3, np.nan, 4]])
        z, mean, std = instance_normalize(x)
        np.testing.assert_allclose(z[:, 0], (x[:, 0] - 2) / np.sqrt(2 / 3 + 1e-8))
        self.assertTrue(np.isnan(z[:, 1]).all())
        np.testing.assert_array_equal(z[:, 2], 0)
        self.assertEqual(mean[2], 4)
        self.assertEqual(std[2], 0)

    def test_gap_not_stable(self):
        seg = trend_segments([0, 1, np.nan, 3, 2])
        self.assertEqual([s['trend'] for s in seg], ['increasing', 'decreasing'])
        self.assertAlmostEqual(sum(s['end'] - s['start'] for s in seg), .2)

    def test_real_templates(self):
        templates = json.loads(Path(__file__).with_name('templates.json').read_text(encoding='utf8'))
        # A sentinel in every group proves every group is formatted and consumed.
        marked = {k: [k + ' ' + v[0]] for k, v in templates.items() if isinstance(v, list)}
        analysis = make_qa([1, 2, 2, 1], 'left_elbow_flex', templates=marked)
        summary = make_qa([1, 2, 2, 1], 'left_elbow_flex', templates=marked, task='summary')
        text = ' '.join([analysis['question'], analysis['answer'], summary['question'], summary['answer']])
        for key in marked:
            self.assertIn(key, text)
        self.assertNotIn('{', text)
        self.assertEqual(analysis['counts'], dict(increasing=1, decreasing=1, stable=1))
        self.assertEqual(summary['overall'], 'stable')
        self.assertEqual(summary['trend_types'], 3)
        self.assertEqual(summary['trend_changes'], 2)

    def test_split_leakage(self):
        base = dict(dataset='berd', subject='x', path='a', label=0, split='train')
        with self.assertRaises(ValueError):
            validate_rows([base, dict(base, split='test', path='b')])

    def test_window_tail_and_alignment(self):
        clip = dict(id='a', dataset='berd', subject='x', split='train', label=0,
                    values=np.arange(11.)[:, None], valid=np.ones((11, 1), bool), channels=['angle'])
        windows = classification_windows([clip], window_points=6, stride=3)
        self.assertEqual([w['start'] for w in windows], [0, .3, .5])
        qa = list(iter_alignment([clip], seed=9, min_points=3, max_points=5))
        self.assertEqual(len(qa) % 2, 0)
        for item in qa:
            self.assertEqual(item['overall'], 'increasing')
        self.assertEqual([q['answer'] for q in qa], [q['answer'] for q in iter_alignment([clip], seed=9, min_points=3, max_points=5)])


if __name__ == '__main__':
    unittest.main()
