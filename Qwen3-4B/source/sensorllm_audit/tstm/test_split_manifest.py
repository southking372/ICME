import unittest
from .split_manifest import with_validation, benchmark_rows


def fixture_rows():
    rows = []
    for corpus, subjects in [('berd', ['actor:1', 'actor:2', 'nonactor:1', 'nonactor:2']),
                             ('kdae', ['small', 'large', 'other'])]:
        for subject in subjects:
            for label in range(7):
                for trial in range(2 if subject == 'small' else 3):
                    rows.append(dict(dataset=corpus, subject=subject, split='train', label=label,
                                     path=f'{corpus}/{subject}/{label}_{trial}'))
        for label in range(7):
            rows.append(dict(dataset=corpus, subject='test', split='test', label=label, path=f'{corpus}/test/{label}'))
    return rows


class SplitTests(unittest.TestCase):
    def test_disjoint_deterministic_and_test_unchanged(self):
        source = fixture_rows()
        result, chosen = with_validation(source)
        self.assertIn(('kdae', 'small'), chosen)
        self.assertEqual(chosen, with_validation(list(reversed(source)))[1])
        self.assertEqual([r for r in source if r['split'] == 'test'], [r for r in result if r['split'] == 'test'])
        self.assertEqual(len(source), len(result))
        for a, b in zip(source, result):
            self.assertEqual({k:v for k,v in a.items() if k != 'split'}, {k:v for k,v in b.items() if k != 'split'})
        for corpus in ('berd', 'kdae'):
            tr = {r['subject'] for r in result if r['dataset'] == corpus and r['split'] == 'train'}
            va = {r['subject'] for r in result if r['dataset'] == corpus and r['split'] == 'val'}
            self.assertFalse(tr & va)
            self.assertEqual({r['label'] for r in result if r['dataset'] == corpus and r['split'] == 'val'}, set(range(7)))

    def test_benchmark_train_only_extreme_durations(self):
        formal, _ = with_validation(fixture_rows())
        durations = {(r['dataset'], r['path']): i for i, r in enumerate(formal)}
        selected = benchmark_rows(formal, durations, per_class=3)
        self.assertEqual(len(selected), 42)
        self.assertTrue(all(r['split'] == 'train' for r in selected))
        for corpus in ('berd', 'kdae'):
            for label in range(7):
                available = [r for r in formal if r['dataset'] == corpus and r['label'] == label and r['split'] == 'train']
                picked = [r for r in selected if r['dataset'] == corpus and r['label'] == label]
                self.assertIn(available[0], picked)
                self.assertIn(available[-1], picked)


if __name__ == '__main__':
    unittest.main()
