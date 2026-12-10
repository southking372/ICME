"""Select eight real clips for CPU preparation and explicit HPC smoke checks.

This is not a scientific train/validation/test benchmark: one original training
subject per corpus is held out solely to exercise the validation code path.
All labels and source relative paths are copied unchanged from the supplied
zero-based full_cnn_manifest. No scheduler or remote execution is involved.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from .data import CLASSES, validate_rows


def select_smoke_rows(rows):
    validate_rows(rows)
    selected = []
    for dataset in ('berd', 'kdae'):
        by_split = defaultdict(lambda: defaultdict(list))
        for row in rows:
            if row['dataset'] == dataset:
                by_split[row['split']][row['subject']].append(row)
        train_subjects = sorted(by_split['train'])
        test_subjects = sorted(by_split['test'])
        if len(train_subjects) < 3 or not test_subjects:
            raise ValueError(f'{dataset} requires three train subjects and one test subject')
        choices = [(train_subjects[0], 'train', 'train'),
                   (train_subjects[1], 'train', 'train'),
                   (train_subjects[2], 'train', 'val'),
                   (test_subjects[0], 'test', 'test')]
        for desired_label, (subject, source_split, split) in enumerate(choices):
            # Deterministic independent of manifest order; use an exact source row.
            candidates = by_split[source_split][subject]
            preferred = [r for r in candidates if r['label'] == desired_label]
            row = min(preferred or candidates, key=lambda r: (r['path'], r['label']))
            selected.append({**row, 'split': split, 'source_split': source_split,
                             'smoke_only': True})
    validate_rows(selected)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--data-root', type=Path, help='Optionally check that all selected raw files exist')
    args = parser.parse_args()
    rows = json.loads(args.manifest.read_text(encoding='utf-8-sig'))
    selected = select_smoke_rows(rows)
    if args.data_root:
        root = args.data_root.resolve()
        for row in selected:
            path = (root / row['path']).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f'path escapes root: {path}')
            if not path.is_file():
                raise FileNotFoundError(path)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists() or args.out.with_suffix('.protocol.json').exists():
        raise FileExistsError('choose a new smoke manifest output')
    args.out.write_text(json.dumps(selected, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
    protocol = {'smoke_only': True, 'classes': CLASSES, 'label_encoding': 'zero_based_classes',
                'source_manifest': str(args.manifest),
                'source_manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                'selection': 'two distinct original train subjects, third train subject as smoke val, one original test subject per corpus',
                'warning': 'Metrics from this eight-clip bundle are pipeline checks only and cannot be reported as model performance.'}
    args.out.with_suffix('.protocol.json').write_text(json.dumps(protocol, indent=2) + '\n', encoding='utf8')
    print(json.dumps(selected, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
