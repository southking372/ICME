"""Outcome-independent small validation split and train-only throughput sample.

Only existing full_cnn_manifest rows are used. Original test rows are immutable.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from .data import validate_rows


def rank(seed, dataset, subject):
    return hashlib.sha256(f'{seed}/{dataset}/{subject}'.encode()).hexdigest()


def summarize(rows):
    summary = {}
    for dataset in sorted({r['dataset'] for r in rows}):
        summary[dataset] = {}
        for split in ('train', 'val', 'test'):
            selected = [r for r in rows if r['dataset'] == dataset and r['split'] == split]
            summary[dataset][split] = dict(clips=len(selected), subjects=sorted({r['subject'] for r in selected}),
                                           class_counts=dict(sorted(Counter(r['label'] for r in selected).items())))
    return summary


def with_validation(rows, seed=42):
    validate_rows(rows)
    if any(r['split'] == 'val' for r in rows):
        raise ValueError('source already contains validation; use the original train/test manifest')
    groups = defaultdict(list)
    for row in rows:
        if row['split'] == 'train':
            groups[(row['dataset'], row['subject'])].append(row)
    eligible = {k: v for k, v in groups.items() if {r['label'] for r in v} == set(range(7))}
    chosen = []
    for prefix in ('actor:', 'nonactor:'):
        candidates = [k for k in eligible if k[0] == 'berd' and k[1].startswith(prefix)]
        if not candidates:
            raise ValueError(f'no all-class BERD subject in {prefix}')
        chosen.append(min(candidates, key=lambda k: rank(seed, *k)))
    candidates = [k for k in eligible if k[0] == 'kdae']
    if not candidates:
        raise ValueError('no all-class KDAE subject')
    chosen.append(min(candidates, key=lambda k: (len(eligible[k]), rank(seed, *k))))
    output = [{**r, 'split': 'val'} if r['split'] == 'train' and (r['dataset'], r['subject']) in chosen else dict(r) for r in rows]
    validate_rows(output)
    for dataset in ('berd', 'kdae'):
        for split in ('train', 'val'):
            if {r['label'] for r in output if r['dataset'] == dataset and r['split'] == split} != set(range(7)):
                raise ValueError(f'{dataset}/{split} loses a class')
    assert [r for r in rows if r['split'] == 'test'] == [r for r in output if r['split'] == 'test']
    return output, chosen


def duration(row, root):
    path = (root / row['path']).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('raw path escapes root')
    if not path.is_file():
        raise FileNotFoundError(path)
    if row['dataset'] == 'berd':
        # This corpus consists of fixed five-second clips; no numeric signal read.
        return 5.0
    frames = None
    with path.open(encoding='utf8', errors='replace') as stream:
        for line in stream:
            if line.lstrip().startswith('Frames:'):
                frames = int(line.split(':', 1)[1])
            if line.lstrip().startswith('Frame Time:'):
                if frames is None:
                    break
                return frames * float(line.split(':', 1)[1])
    raise ValueError(f'BVH header lacks frame duration: {path}')


def benchmark_rows(rows, durations, per_class=6, seed=42):
    if per_class < 2:
        raise ValueError('per_class must be at least two to include duration endpoints')
    validate_rows(rows)
    selected = []
    for dataset in ('berd', 'kdae'):
        for label in range(7):
            group = [r for r in rows if r['dataset'] == dataset and r['split'] == 'train' and r['label'] == label]
            group.sort(key=lambda r: (durations[(dataset, r['path'])], rank(seed, dataset, r['path'])))
            if len(group) < per_class:
                raise ValueError(f'insufficient training rows: {dataset}/{label}')
            # Endpoints and equally spaced ranks cover shortest/longest and middle durations.
            indices = [round(i * (len(group) - 1) / (per_class - 1)) for i in range(per_class)]
            selected.extend(dict(group[i]) for i in indices)
    validate_rows(selected)
    return selected


def write_new(path, data):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--data-root', type=Path)
    args = parser.parse_args()
    source = args.manifest.read_bytes()
    rows = json.loads(source.decode('utf-8-sig'))
    protocol = dict(source_manifest=str(args.manifest), source_sha256=hashlib.sha256(source).hexdigest(),
                    seed=args.seed, outcome_independent=True)
    if args.benchmark:
        if args.data_root is None:
            raise ValueError('--benchmark requires --data-root')
        durations = {(r['dataset'], r['path']): duration(r, args.data_root) for r in rows if r['split'] == 'train'}
        output = benchmark_rows(rows, durations, seed=args.seed)
        protocol.update(benchmark_only=True, selection='six duration-rank quantiles per class per corpus; train only',
                        clips=[dict(dataset=r['dataset'], path=r['path'], seconds=durations[(r['dataset'], r['path'])]) for r in output])
    else:
        output, chosen = with_validation(rows, args.seed)
        protocol.update(selected_validation_subjects=chosen,
                        rationale='BERD: one actor and one nonactor selected by seeded SHA256 among all-seven-class subjects; KDAE: smallest all-seven-class training subject, SHA256 tie break. Preserve scarce training data; no outcome-based choice.',
                        omitted_prior_validation_restored=False, test_rows_unchanged=True)
    protocol['summary'] = summarize(output)
    write_new(args.out, output)
    write_new(args.out.with_suffix('.protocol.json'), protocol)
    print(json.dumps(protocol, indent=2))


if __name__ == '__main__':
    main()
