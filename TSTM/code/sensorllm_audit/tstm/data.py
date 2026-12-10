"""Fresh 61-channel TSTM bundles and SensorLLM window construction.

Manifest labels must explicitly use the existing full_cnn_manifest zero-based order.
No dataset-wide fitted normalization and no implicit validation split are used.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import numpy as np

CLASSES = ['happiness', 'sadness', 'surprise', 'anger', 'disgust', 'fear', 'neutral']


def instance_normalize(values, valid=None, epsilon=1e-8):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    mask = np.isfinite(x) if valid is None else np.asarray(valid, bool) & np.isfinite(x)
    count = mask.sum(axis=0)
    mean = np.divide(np.where(mask, x, 0).sum(axis=0), count,
                     out=np.zeros(x.shape[1]), where=count > 0)
    variance = np.divide(np.where(mask, x - mean, 0).__pow__(2).sum(axis=0), count,
                         out=np.zeros_like(mean), where=count > 0)
    std = np.sqrt(variance)
    normalized = np.where(mask, (x - mean) / np.sqrt(variance + epsilon), np.nan)
    return normalized.astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def validate_rows(rows):
    assignments, paths = {}, set()
    for row in rows:
        if row['dataset'] not in {'berd', 'kdae'}:
            raise ValueError('unsupported dataset')
        if not isinstance(row['subject'], str) or not row['subject'].strip():
            raise ValueError('subject must be nonempty')
        key = (row['dataset'], row['subject'])
        if row['split'] not in {'train', 'val', 'test'}:
            raise ValueError('split must be train, val, or test')
        if key in assignments and assignments[key] != row['split']:
            raise ValueError(f'subject crosses splits: {key}')
        assignments[key] = row['split']
        path = (row['dataset'], row['path'].replace('\\', '/'))
        if path in paths:
            raise ValueError(f'duplicate clip: {path}')
        paths.add(path)
        if type(row['label']) is not int or not 0 <= row['label'] < 7:
            raise ValueError('labels must be zero-based integers 0..6 in CLASSES order')
    if not rows:
        raise ValueError('empty manifest')


def prepare(manifest, data_root, out):
    from time_series_tabular_motion.convert import VERSION, align, grid_edges, measure
    from time_series_tabular_motion.export import LOADERS, validate_manifest
    rows = json.loads(Path(manifest).read_text(encoding='utf-8-sig'))
    validate_rows(rows)
    items = validate_manifest(rows, Path(data_root))
    root = Path(data_root).resolve()
    if any(not path.is_relative_to(root) for _, path in items):
        raise ValueError('manifest path escapes data root (including symlink targets)')
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    (out / 'clips').mkdir()
    records, order, fields = [], None, None
    for index, (row, path) in enumerate(items):
        skeleton = LOADERS[row['dataset']](path)
        edges = grid_edges(skeleton)
        measured, _ = measure(skeleton)
        if order is None:
            order = list(measured)
            fields = {name: asdict(field) for name, (field, _) in measured.items()}
            if len(order) != 61:
                raise ValueError(f'expected current 61-channel ruleset, got {len(order)}')
        if list(measured) != order:
            raise ValueError('channel order changed')
        # measure() already unwraps pelvis_yaw BEFORE averaging; do not wrap it again.
        values = np.stack([align(source, skeleton, edges)[0]
                           for _, source in measured.values()], axis=1).astype(np.float32)
        clip_id = hashlib.sha256((row['dataset'] + '/' + row['path'].replace('\\', '/')).encode()).hexdigest()[:24]
        filename = f'clips/{clip_id}.npz'
        np.savez_compressed(out / filename, values=values, valid=np.isfinite(values), edges=edges)
        records.append({**row, 'id': clip_id, 'file': filename, 'n_points': len(values)})
        if (index + 1) % 100 == 0:
            print(f'prepared {index + 1}/{len(items)}', flush=True)
    metadata = {'format': 1, 'channels': order, 'classes': CLASSES, 'ruleset': VERSION,
                'fields': fields, 'sample_rate': 10.0, 'grid_step_s': 0.1,
                'label_encoding': 'zero_based_classes', 'yaw': 'unwrapped by TSTM measure before bin averaging'}
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf8')
    (out / 'clips.json').write_text(json.dumps(records, indent=2), encoding='utf8')
    return metadata, records


def load_bundle(path):
    path = Path(path)
    metadata = json.loads((path / 'metadata.json').read_text(encoding='utf8'))
    clips = json.loads((path / 'clips.json').read_text(encoding='utf8'))
    validate_rows(clips)
    if (metadata.get('format') != 1 or metadata['classes'] != CLASSES
            or len(metadata['channels']) != 61 or len(set(metadata['channels'])) != 61
            or metadata.get('sample_rate') != 10.0 or metadata.get('grid_step_s') != .1):
        raise ValueError('incompatible classes or channel schema')
    ids, files = set(), set()
    for clip in clips:
        source_path = (path / clip['file']).resolve()
        if not source_path.is_relative_to(path.resolve()):
            raise ValueError('bundle file escapes data directory')
        if clip['id'] in ids or source_path in files:
            raise ValueError('duplicate clip ID or bundle file')
        ids.add(clip['id'])
        files.add(source_path)
        with np.load(source_path, allow_pickle=False) as source:
            clip.update(values=source['values'], valid=source['valid'], edges=source['edges'])
        if (clip['values'].ndim != 2 or clip['values'].shape[1] != 61
                or len(clip['values']) < 2 or not np.issubdtype(clip['values'].dtype, np.floating)):
            raise ValueError('invalid clip shape')
        if (clip['valid'].shape != clip['values'].shape or clip['valid'].dtype != np.bool_
                or np.any(clip['valid'] & ~np.isfinite(clip['values']))):
            raise ValueError('invalid mask shape')
        edges = clip['edges']
        if (edges.shape != (len(clip['values']) + 1,) or not np.isfinite(edges).all()
                or not np.all(np.diff(edges) > 0) or abs(edges[0]) > 1e-8
                or not np.allclose(np.diff(edges)[:-1], .1, atol=1e-7)
                or np.diff(edges)[-1] > .100001):
            raise ValueError('invalid 0.1-second grid edges')
        clip['channels'] = metadata['channels']
    return metadata, clips


def classification_windows(clips, window_points=50, stride=25):
    if window_points < 2 or not 0 < stride <= window_points:
        raise ValueError('require window_points >= 2 and 0 < stride <= window_points')
    result = []
    for clip in clips:
        n = len(clip['values'])
        starts = list(range(0, max(1, n - window_points + 1), stride))
        # Include a full tail window rather than silently discarding end-of-clip evidence.
        if n > window_points and starts[-1] != n - window_points:
            starts.append(n - window_points)
        for start in starts:
            stop = min(n, start + window_points)
            if stop - start < 2:
                continue
            result.append({'values': clip['values'][start:stop], 'valid': clip['valid'][start:stop],
                           'channel_indices': list(range(clip['values'].shape[1])),
                           'label': clip['label'], 'clip_id': clip['id'], 'dataset': clip['dataset'],
                           'subject': clip['subject'], 'split': clip['split'],
                           'start': start / 10, 'end': (stop - 1) / 10})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--manifest', required=True, type=Path)
    p.add_argument('--data-root', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    prepare(args.manifest, args.data_root, args.out)


if __name__ == '__main__':
    main()
