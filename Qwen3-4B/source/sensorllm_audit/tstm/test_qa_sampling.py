import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from .data import load_bundle
from .qa_sampling import load_qa_cache, prepare_cache, reservoir, paired_reservoir, pair_key
from .test_train import synthetic_bundle


def candidates(n):
    for i in range(n):
        yield dict(clip_id=str(i), channel_indices=[0], start=0., values=np.zeros((5,1)),
                   question='Q', answer='A', task='summary')


class SamplingTests(unittest.TestCase):
    def test_paired_reservoir_retains_both_tasks_and_whole_pool(self):
        def stream():
            for row in candidates(100):
                yield dict(row,task='analysis',answer='analysis A')
                yield row
        selected, stats=paired_reservoir(stream(),20,42)
        self.assertEqual(stats['available'],200)
        self.assertEqual(stats['paired_windows'],10)
        self.assertEqual(stats['task_counts'],{'analysis':10,'summary':10})
        self.assertEqual(selected,paired_reservoir(stream(),20,42)[0])
        self.assertTrue(any(int(r['clip_id'])>80 for r in selected))
        for a,b in zip(selected[::2],selected[1::2]):
            self.assertEqual(pair_key(a),pair_key(b))
            self.assertEqual([a['task'],b['task']],['analysis','summary'])
        with self.assertRaises(ValueError):
            paired_reservoir(stream(),3,42)
        with self.assertRaisesRegex(ValueError,'incomplete'):
            paired_reservoir(iter([next(candidates(1))]),2,42)

    def test_mixed_cache_roundtrip_and_pair_corruption(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);data=root/'bundle';data.mkdir();synthetic_bundle(data)
            cache=root/'cache';manifest=prepare_cache(data,'berd',10,6,42,cache,qa_types='both')
            meta,clips=load_bundle(data)
            loaded,records=load_qa_cache(cache,meta,clips)
            self.assertEqual(loaded['format'],2)
            self.assertEqual(loaded['qa_types'],['analysis','summary'])
            self.assertEqual(len(records['train']),10)
            self.assertEqual(sum(r['task']=='analysis' for r in records['train']),5)
            for a,b in zip(records['train'][::2],records['train'][1::2]):
                self.assertEqual(pair_key(a),pair_key(b))
                np.testing.assert_array_equal(a['values'],b['values'])
            path=cache/'qatrain.jsonl'
            rows=[json.loads(l) for l in path.read_text(encoding='utf8').splitlines()]
            rows[1]['channel_indices']=[60] # create an orphan summary despite valid file hashes
            path.write_text('\n'.join(json.dumps(r) for r in rows)+'\n',encoding='utf8')
            manifest['splits']['train']['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
            keys=[pair_key(r)+(r['task'],) for r in rows]
            manifest['splits']['train']['selection_fingerprint']=hashlib.sha256(json.dumps(keys,separators=(',',':')).encode()).hexdigest()
            (cache/'manifest.json').write_text(json.dumps(manifest),encoding='utf8')
            with self.assertRaisesRegex(ValueError,'pairs'):
                load_qa_cache(cache,meta,clips)

    def test_uniform_reservoir_full_pool_and_reproducibility(self):
        rows, stats = reservoir(candidates(100), 10, 42)
        self.assertEqual(stats['available'], 100)
        self.assertEqual(rows, reservoir(candidates(100), 10, 42)[0])
        self.assertTrue(any(int(r['clip_id']) > 80 for r in rows))
        counts = np.zeros(10)
        for seed in range(2000):
            selected, _ = reservoir(candidates(10), 2, seed)
            for r in selected:
                counts[int(r['clip_id'])] += 1
        self.assertTrue(np.all((counts > 300) & (counts < 500)), counts)
        with self.assertRaises(ValueError):
            reservoir(candidates(4), 5, 42)

    def test_cache_roundtrip_source_and_tamper_validation(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root/'bundle'; data.mkdir(); synthetic_bundle(data)
            destination = root/'cache'
            manifest = prepare_cache(data, 'berd', 10, 5, 42, destination)
            metadata, clips = load_bundle(data)
            loaded, rows = load_qa_cache(destination, metadata, clips)
            self.assertEqual(manifest, loaded)
            self.assertEqual([len(rows[s]) for s in ('train','val')], [10,5])
            self.assertTrue(all(r['task']=='summary' for r in rows['train']))
            source = next(c for c in clips if c['id']==rows['train'][0]['clip_id'])
            self.assertTrue(np.shares_memory(rows['train'][0]['values'], source['values']))
            source['values'][0,0] += 1
            with self.assertRaisesRegex(ValueError, 'signature'):
                load_qa_cache(destination, metadata, clips)
            source['values'][0,0] -= 1
            file = destination/'qatrain.jsonl'; file.write_text(file.read_text(encoding='utf8')+'\n',encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'hash'):
                load_qa_cache(destination, metadata, clips)

    def test_forged_test_record_rejected_even_with_new_file_hash(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary); data=root/'bundle';data.mkdir();synthetic_bundle(data)
            cache=root/'cache';manifest=prepare_cache(data,'berd',5,3,42,cache)
            file=cache/'qatrain.jsonl';rows=[json.loads(l) for l in file.read_text(encoding='utf8').splitlines()]
            rows[0]['clip_id']='2'  # the synthetic test subject
            file.write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
            manifest['splits']['train']['sha256']=hashlib.sha256(file.read_bytes()).hexdigest()
            (cache/'manifest.json').write_text(json.dumps(manifest))
            meta, clips=load_bundle(data)
            with self.assertRaisesRegex(ValueError, 'leakage'):
                load_qa_cache(cache,meta,clips)


if __name__ == '__main__':
    unittest.main()
