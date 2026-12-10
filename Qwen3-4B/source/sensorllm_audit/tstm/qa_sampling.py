"""Fixed summary-only or paired analysis/summary QA reservoirs.

Sensor-window generation retains its own seed/RNG and both QA tasks are generated
before filtering; reservoir sampling has an independent RNG. No test QA is used.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import numpy as np
from .data import CLASSES, load_bundle
from .qa import iter_alignment


def signature(metadata, clips):
    from .train import bundle_signature
    return bundle_signature(metadata, clips)


def source_hashes():
    return {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ('qa.py', 'templates.json')}


def compact(record):
    start = round(record['start'] * 10)
    return {k: record[k] for k in ('clip_id', 'channel_indices', 'question', 'answer', 'task')} | {
        'start_index': start, 'stop_index': start + len(record['values'])}


def pair_key(record):
    return (record['clip_id'], tuple(record['channel_indices']), record['start_index'], record['stop_index'])


def reservoir(records, limit, seed):
    if limit < 1:
        raise ValueError('limit must be positive')
    rng = random.Random(seed)
    selected, available = [], 0
    pool_clips, pool_channels, pool_pairs = set(), set(), set()
    for record in records:
        if record['task'] != 'summary':
            continue
        item = compact(record)
        available += 1
        if available % 100000 == 0:
            print(f'scanned {available} summary candidates', flush=True)
        pool_clips.add(item['clip_id'])
        pool_channels.update(item['channel_indices'])
        pool_pairs.add((item['clip_id'], item['channel_indices'][0]))
        if len(selected) < limit:
            selected.append(item)
        else:
            target = rng.randrange(available)
            if target < limit:
                selected[target] = item
    if available < limit:
        raise ValueError(f'requested {limit} summaries but pool contains only {available}')
    # Fixed order remains independent of training's per-epoch shuffle.
    selected.sort(key=pair_key)
    keys = [pair_key(r) for r in selected]
    if len(set(keys)) != len(keys):
        raise ValueError('duplicate selected sensor window')
    stats = dict(available=available, selected=len(selected), unique_pairs=len(set(keys)),
                 selection_fingerprint=hashlib.sha256(json.dumps(keys, separators=(',', ':')).encode()).hexdigest(),
                 pool_clips=len(pool_clips), selected_clips=len({r['clip_id'] for r in selected}),
                 pool_channels=sorted(pool_channels), selected_channels=sorted({c for r in selected for c in r['channel_indices']}),
                 pool_clip_channel_pairs=len(pool_pairs),
                 selected_clip_channel_pairs=len({(r['clip_id'],r['channel_indices'][0]) for r in selected}),
                 channel_counts={str(k): v for k,v in sorted(Counter(r['channel_indices'][0] for r in selected).items())})
    return selected, stats


def paired_reservoir(records, limit, seed):
    """Algorithm R over sensor windows; retain both tasks for each sampled window."""
    if limit < 2 or limit % 2:
        raise ValueError('paired QA limit must be a positive even number')
    target_count, available = limit // 2, 0
    rng, selected = random.Random(seed), []
    pool_clips, pool_channels, pool_pairs = set(), set(), set()
    records = iter(records)
    for first in records:
        second = next(records, None)
        if second is None:
            raise ValueError('source contains incomplete QA pair')
        pair = [compact(first), compact(second)]
        if ({r['task'] for r in pair} != {'analysis', 'summary'}
                or pair_key(pair[0]) != pair_key(pair[1])):
            raise ValueError('source QA tasks must describe the same sensor window')
        pair.sort(key=lambda r:r['task'])
        available += 1
        item = pair[0]
        pool_clips.add(item['clip_id'])
        pool_channels.update(item['channel_indices'])
        pool_pairs.add((item['clip_id'], item['channel_indices'][0]))
        if len(selected) < target_count:
            selected.append(pair)
        else:
            index = rng.randrange(available)
            if index < target_count:
                selected[index] = pair
    if available < target_count:
        raise ValueError(f'requested {target_count} windows but pool contains only {available}')
    selected.sort(key=lambda pair:pair_key(pair[0]))
    selected = [r for pair in selected for r in pair]
    keys = [pair_key(r) + (r['task'],) for r in selected]
    if len(set(keys)) != len(keys):
        raise ValueError('duplicate selected QA key')
    stats = dict(available=available*2, selected=len(selected), unique_pairs=len(keys),
                 available_paired_windows=available, paired_windows=target_count,
                 task_counts={'analysis':target_count,'summary':target_count},
                 selection_fingerprint=hashlib.sha256(json.dumps(keys,separators=(',', ':')).encode()).hexdigest(),
                 pool_clips=len(pool_clips), selected_clips=len({r['clip_id'] for r in selected}),
                 pool_channels=sorted(pool_channels), selected_channels=sorted({c for r in selected for c in r['channel_indices']}),
                 pool_clip_channel_pairs=len(pool_pairs),
                 selected_clip_channel_pairs=len({(r['clip_id'],r['channel_indices'][0]) for r in selected}),
                 channel_counts={str(k):v for k,v in sorted(Counter(r['channel_indices'][0] for r in selected).items())})
    return selected, stats


def prepare_cache(data, dataset, train_limit, val_limit, seed, output, qa_types='summary'):
    if qa_types not in {'summary', 'both'}:
        raise ValueError('qa_types must be summary or both')
    if qa_types == 'both' and (train_limit < 2 or val_limit < 2 or train_limit % 2 or val_limit % 2):
        raise ValueError('paired QA limits must be positive even numbers')
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    metadata, all_clips = load_bundle(Path(data))
    clips = [c for c in all_clips if c['dataset'] == dataset]
    manifest = dict(format=1 if qa_types == 'summary' else 2, dataset=dataset,
                    qa_types=['summary'] if qa_types == 'summary' else ['analysis','summary'], seed=seed,
                    sampling='uniform reservoir over complete summary pool; separate RNG per split' if qa_types == 'summary' else 'uniform paired-window reservoir; retain both tasks; separate RNG per split',
                    min_points=5, max_points=50, source_signature=signature(metadata, clips),
                    source_hashes=source_hashes(), channels=metadata['channels'], classes=CLASSES,
                    limits={'train':train_limit, 'val':val_limit}, splits={})
    output.mkdir(parents=True)
    for index, (split, limit) in enumerate((('train', train_limit), ('val', val_limit))):
        rows = [c for c in clips if c['split'] == split]
        if not rows:
            raise ValueError(f'{split} is empty')
        sampler = reservoir if qa_types == 'summary' else paired_reservoir
        summaries, stats = sampler(iter_alignment(rows, seed=seed, min_points=5, max_points=50),
                                     limit, seed + index * 1_000_003)
        filename = f'qa{split}.jsonl'
        path = output / filename
        with path.open('w', encoding='utf8', newline='\n') as stream:
            for record in summaries:
                stream.write(json.dumps(record, separators=(',', ':'), ensure_ascii=False) + '\n')
        stats.update(file=filename, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        manifest['splits'][split] = stats
        print(split, json.dumps({k:stats[k] for k in ('available','selected','unique_pairs','sha256','selected_clips')}), flush=True)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf8')
    return manifest


def load_qa_cache(path, metadata, clips):
    path = Path(path)
    manifest = json.loads((path / 'manifest.json').read_text(encoding='utf8'))
    mixed = manifest.get('format') == 2
    expected_tasks = ['analysis','summary'] if mixed else ['summary']
    if (manifest.get('format') not in {1,2} or manifest.get('qa_types') != expected_tasks
            or manifest.get('classes') != CLASSES or manifest.get('channels') != metadata['channels']
            or manifest.get('min_points') != 5 or manifest.get('max_points') != 50
            or manifest.get('source_hashes') != source_hashes()):
        raise ValueError('incompatible QA cache schema or source')
    selected_clips = [c for c in clips if c['dataset'] == manifest['dataset']]
    if signature(metadata, selected_clips) != manifest.get('source_signature'):
        raise ValueError('QA cache source signature mismatch')
    lookup = {c['id']: c for c in selected_clips}
    result = {}
    if set(manifest['splits']) != {'train', 'val'}:
        raise ValueError('cache must contain train and val only')
    for split in ('train', 'val'):
        stats = manifest['splits'][split]
        source = (path / stats['file']).resolve()
        if not source.is_relative_to(path.resolve()):
            raise ValueError('cache file escapes directory')
        content = source.read_bytes()
        if hashlib.sha256(content).hexdigest() != stats['sha256']:
            raise ValueError('QA cache content hash mismatch')
        records, keys = [], []
        for line in content.decode('utf8').splitlines():
            row = json.loads(line)
            clip = lookup.get(row['clip_id'])
            indices, a, b = row['channel_indices'], row['start_index'], row['stop_index']
            if (clip is None or clip['split'] != split or row['task'] not in expected_tasks
                    or len(indices) != 1 or type(indices[0]) is not int or not 0 <= indices[0] < len(metadata['channels'])
                    or type(a) is not int or type(b) is not int or not 0 <= a < b <= len(clip['values'])
                    or not 5 <= b-a <= 50 or not isinstance(row['question'], str) or not row['question'].strip()
                    or not isinstance(row['answer'], str) or not row['answer'].strip()):
                raise ValueError('invalid QA cache record or split leakage')
            # Slice columns as a range to preserve a view rather than advanced-index copying.
            c = indices[0]
            values, valid = clip['values'][a:b, c:c+1], clip['valid'][a:b, c:c+1]
            if not valid.all() or not np.isfinite(values).all():
                raise ValueError('cached summary contains missing observations')
            records.append({**row, 'values': values, 'valid': valid, 'start': a/10, 'end': (b-1)/10})
            keys.append(pair_key(row) + (row['task'],) if mixed else pair_key(row))
        if (len(records) != stats['selected'] or len(records) != manifest['limits'][split]
                or stats['available'] < len(records) or len(set(keys)) != len(keys)
                or len(set(keys)) != stats['unique_pairs']
                or hashlib.sha256(json.dumps(keys, separators=(',', ':')).encode()).hexdigest() != stats['selection_fingerprint']):
            raise ValueError('QA cache counts or uniqueness mismatch')
        if mixed:
            pairs = {}
            for row in records:
                pairs.setdefault(pair_key(row), []).append(row['task'])
            task_counts = dict(Counter(row['task'] for row in records))
            if (len(records) % 2 or any(sorted(tasks) != expected_tasks for tasks in pairs.values())
                    or stats.get('paired_windows') != len(pairs) or stats.get('task_counts') != task_counts
                    or stats.get('available_paired_windows', -1) * 2 != stats['available']):
                raise ValueError('mixed QA cache contains incomplete or inconsistent pairs')
        result[split] = records
    return manifest, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--dataset', required=True, choices=['berd','kdae'])
    p.add_argument('--train-limit', required=True, type=int)
    p.add_argument('--val-limit', required=True, type=int)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--qa-types', choices=['summary','both'], default='summary')
    args = parser.parse_args()
    prepare_cache(args.data, args.dataset, args.train_limit, args.val_limit, args.seed, args.output, args.qa_types)


if __name__ == '__main__':
    main()
