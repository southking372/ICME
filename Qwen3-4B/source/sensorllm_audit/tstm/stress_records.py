"""Materialize exact longest training QA rows from token-preflight descriptors."""
import argparse
import json
from pathlib import Path
import numpy as np


def materialize(preflight, bundle):
    lookup = {r['id']: r for r in json.loads((bundle / 'clips.json').read_text(encoding='utf8'))}
    per_dataset = {}
    classification = []
    descriptors_by_phase = [('align', key, rows) for key, rows in preflight['longest_train_qa'].items()]
    descriptors_by_phase += [('classify', key, rows) for key, rows in preflight.get('longest_train_classification', {}).items()]
    for phase, key, descriptors in descriptors_by_phase:
        records = []
        for descriptor in descriptors:
            clip = lookup[descriptor['clip_id']]
            if clip['split'] != 'train':
                raise ValueError('stress row is not from training')
            indices = descriptor['channel_indices']
            start = round(descriptor['start'] * 10)
            stop = start + descriptor['n_points']
            with np.load(bundle / clip['file'], allow_pickle=False) as source:
                values = source['values'][start:stop][:, indices]
                valid = source['valid'][start:stop][:, indices]
            if len(values) != descriptor['n_points'] or (phase == 'align' and not valid.all()):
                raise ValueError('descriptor is incompatible with numeric source')
            fields = ['question','answer','channel_indices','clip_id','start','end','task'] if phase == 'align' else ['channel_indices','clip_id','start','end','label','classes','subject']
            record = {k: descriptor[k] for k in fields}
            record.update(values=np.where(np.isfinite(values), values, None).tolist(), valid=valid.tolist(), token_count=descriptor['tokens'],
                          dataset=clip['dataset'], split='train', subject=clip['subject'])
            records.append(record)
        if phase == 'align':
            per_dataset[key.split('/')[0]] = records
        else:
            classification.extend(records)
    pooled = sorted([r for rows in per_dataset.values() for r in rows],
                    key=lambda r:(r['token_count'], r['dataset'], r['clip_id'], r['start'], r['task']), reverse=True)[:32]
    classification.sort(key=lambda r:(r['token_count'],r['dataset'],r['clip_id'],r['start']), reverse=True)
    return dict(align=pooled, classify=classification[:32], per_dataset_alignment=per_dataset,
                metadata=dict(source_hashes=preflight['source_hashes'], tokenizer=preflight['tokenizer'],
                              training_only=True, complete_preflight=preflight.get('complete', False)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', required=True, type=Path)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    result = materialize(json.loads(args.preflight.read_text(encoding='utf8')), args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n', encoding='utf8')
    print('materialized', len(result['align']), 'alignment and', len(result['classify']), 'classification rows; bytes', args.out.stat().st_size)


if __name__ == '__main__':
    main()
