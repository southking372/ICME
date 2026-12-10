"""Prepare or execute the no-Qwen frozen-head ablation over pinned frozen features."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from sensorllm_audit.tstm.classical_readouts import atomic_json, sha256
from .configs import BATCH, BONES, DATASETS, EPOCHS, HEAD, MAX_GRAD_NORM, SEEDS, WEIGHT_DECAY, make_jobs

OWN_FILES = ('configs.py', 'noqwen.py', 'run.py', 'test_noqwen.py')


def source_hashes():
    own = Path(__file__).parent
    tstm = own.parent.parent / 'tstm'
    hashes = {n: sha256(own / n) for n in OWN_FILES}
    hashes.update({'tstm/bone_peak_fusion.py': sha256(tstm / 'bone_peak_fusion.py'),
                   'tstm/classical_readouts.py': sha256(tstm / 'classical_readouts.py')})
    return hashes


def _group_stats(rows):
    out = {}
    for key, rr in rows.items():
        seeds = sorted(r['job']['seed'] for r in rr)
        val = [r['val_selected_validation']['macro_f1'] for r in rr]
        test = [r['val_selected_test']['macro_f1'] for r in rr]
        peak = [r['test_peak']['macro_f1'] for r in rr]
        out[key] = dict(n=len(rr), seeds=seeds,
                        mean_selected_validation=float(np.mean(val)),
                        val_selected_test=dict(mean=float(np.mean(test)),
                                               std=float(np.std(test, ddof=1)) if len(test) > 1 else None,
                                               accuracy_mean=float(np.mean([r['val_selected_test']['accuracy'] for r in rr]))),
                        test_best_across_seeds=float(max(test)),
                        test_peak_diagnostic=float(max(peak)))
    return out


def report(output):
    rows = {}
    for path in output.glob('*/result.json'):
        try:
            r = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not r.get('complete'):
            continue
        j = r['job']
        if j['arm'] != 'frozen2':
            continue
        rows.setdefault('/'.join((j['dataset'], j['bone'])), []).append(r)
    summary = dict(completed=sum(len(v) for v in rows.values()), expected_total=len(make_jobs()),
                   frozen2=_group_stats(rows))
    summary['reporting_rule'] = ('Primary: val-selected TEST mean and sample std over the ten paired '
                                 'seeds; test_best_across_seeds and test_peak_diagnostic are oracle diagnostics only.')
    atomic_json(output / 'summary.json', summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--make-manifest', action='store_true')
    p.add_argument('--features-root', type=Path)
    p.add_argument('--berd-cache', type=Path)
    p.add_argument('--kdae-cache', type=Path)
    p.add_argument('--selection-file', type=Path)
    p.add_argument('--stage', choices=('A', 'report'))
    p.add_argument('--worker', type=int, default=0)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--cpu-threads', type=int, default=1)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    if a.make_manifest:
        if a.manifest.exists():
            raise FileExistsError(a.manifest)
        if not all((a.features_root, a.berd_cache, a.kdae_cache, a.selection_file)):
            p.error('features root, cache paths and selection file are required')
        selection = json.loads(a.selection_file.read_text())
        if selection.get('smoke'):
            raise ValueError('refusing to build on smoke selection')
        cnn_config = selection['cnn_config']
        features = {}
        for dataset in DATASETS:
            for bone in BONES:
                for seed in SEEDS:
                    name = f'{dataset}_native_bone_{bone}_s{seed}.npz'
                    path = Path(a.features_root) / name
                    features[name] = dict(path=str(path), sha256=sha256(path))
            for seed in SEEDS:
                name = f'{dataset}_cnn_{cnn_config}_s{seed}.npz'
                path = Path(a.features_root) / name
                features[name] = dict(path=str(path), sha256=sha256(path))
        m = dict(
            version='frozen10-noqwen-20261130-v1', jobs=make_jobs(), epochs=EPOCHS, batch_size=BATCH,
            weight_decay=WEIGHT_DECAY, max_grad_norm=MAX_GRAD_NORM, head=HEAD,
            bones=list(BONES), datasets=list(DATASETS), seeds=list(SEEDS),
            cnn_config=cnn_config,
            cnn_selection_sha256=sha256(a.selection_file),
            features_root=str(a.features_root), features=features,
            caches={k: dict(path=str(v), sha256=sha256(v))
                    for k, v in (('berd', a.berd_cache), ('kdae', a.kdae_cache))},
            experiment_source_sha256=source_hashes(),
            protocol=('No-Qwen ablation arm over frozen10 branch features: identical staged-frozen '
                      'protocol and F08-mirroring head, minus the Qwen branch. Every frozen feature '
                      'file, both label caches and the frozen10 selection file are sha256-pinned; the '
                      'CNN configuration is taken from the frozen10 selection (never from TEST). '
                      'Reporting: per-dataset val-selected TEST mean/std over ten paired seeds; '
                      'TEST-best-across-seeds and TEST-peak are oracle diagnostics.'))
        m['manifest_sha256'] = hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()
        atomic_json(a.manifest, m)
        print(json.dumps(dict(state='MANIFEST_CREATED', jobs=len(m['jobs']),
                              features=len(features), cnn_config=cnn_config)), flush=True)
        return
    m = json.loads(a.manifest.read_text())
    if m['experiment_source_sha256'] != source_hashes():
        raise ValueError('experimental source changed')
    if m['jobs'] != json.loads(json.dumps(make_jobs())):
        raise ValueError('job definitions differ from frozen plan')
    if a.stage == 'report':
        s = report(a.output)
        print(json.dumps(dict(state='REPORT_DONE', completed=s['completed'],
                              expected=s['expected_total'])), flush=True)
        return
    if not 0 <= a.worker < a.workers:
        raise ValueError('invalid worker')
    if a.stage == 'A':
        from .noqwen import worker
        worker(a, m)
    else:
        p.error('--stage is required for worker execution')


if __name__ == '__main__':
    main()
