"""Prepare or execute the frozen10 staged pipeline through pinned sources."""
import argparse
import json
from pathlib import Path

import numpy as np

from sensorllm_audit.tstm.classical_readouts import atomic_json, sha256
from .configs import (BATCH, BONES, CNN_CANDIDATES, DATASETS, EPOCHS, HEAD, MAX_GRAD_NORM,
                      SEEDS_FUSION, SEEDS_SEARCH, WEIGHT_DECAY, make_jobs, select_cnn_config)

OWN_FILES = ('configs.py', 'branches.py', 'frozen.py', 'run.py')
PINNED_TSTM = ('joint_models.py', 'joint_data.py', 'classical_readouts.py',
               'bone_peak_fusion.py', 'strong_readout_search.py')


def source_hashes():
    own = Path(__file__).parent
    tstm = own.parent.parent / 'tstm'
    hashes = {n: sha256(own / n) for n in OWN_FILES}
    hashes.update({'tstm/' + n: sha256(tstm / n) for n in PINNED_TSTM})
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
    rows = {'bone_native': {}, 'cnn_only': {}, 'frozen_head': {}}
    for path in output.glob('*/result.json'):
        try:
            r = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not r.get('complete'):
            continue
        j = r['job']
        if j['arm'] == 'bone_native':
            key = '/'.join((j['dataset'], j['bone']))
        elif j['arm'] == 'cnn_only':
            key = '/'.join((j['dataset'], j['config']['name']))
        elif j['arm'] == 'frozen_head':
            key = '/'.join((j['dataset'], j['bone']))
        else:
            continue
        rows[j['arm']].setdefault(key, []).append(r)
    summary = dict(completed=sum(len(v) for g in rows.values() for v in g.values()),
                   expected_total=len(make_jobs()),
                   bone_native=_group_stats(rows['bone_native']),
                   cnn_only=_group_stats(rows['cnn_only']),
                   frozen_head=_group_stats(rows['frozen_head']))
    selection_path = output / 'selection.json'
    if selection_path.exists():
        summary['selection'] = json.loads(selection_path.read_text())
    # Predeclared primary: per dataset, the bone with the highest 10-seed mean
    # VAL macro F1 among the frozen-head arms. TEST never selects.
    summary['primary_bone_by_dataset'] = {}
    for dataset in DATASETS:
        candidates = [(g['mean_selected_validation'], bone) for bone, g in summary['frozen_head'].items()
                      if g['n'] == len(SEEDS_FUSION) and bone.startswith(dataset + '/')]
        if candidates:
            summary['primary_bone_by_dataset'][dataset] = max(candidates)[1].split('/', 1)[1]
    # Search-subset table recomputed straight from raw rows for exactness.
    cnn_rows = []
    for path in output.glob('*/result.json'):
        try:
            r = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if r.get('complete') and r['job']['arm'] == 'cnn_only':
            cnn_rows.append(r)
    subset = {}
    for config in CNN_CANDIDATES:
        vals = {}
        for r in cnn_rows:
            j = r['job']
            if j['config']['name'] == config and j['seed'] in SEEDS_SEARCH:
                vals.setdefault(j['dataset'], []).append(r['val_selected_validation']['macro_f1'])
        if all(ds in vals and len(vals[ds]) == len(SEEDS_SEARCH) for ds in DATASETS):
            subset[config] = {ds: float(np.mean(vals[ds])) for ds in DATASETS}
            subset[config]['equal_weight_mean'] = float(np.mean([subset[config][ds] for ds in DATASETS]))
    summary['cnn_selection_search_subset'] = subset
    summary['cnn_selected_config'] = select_cnn_config(cnn_rows)
    summary['reporting_rule'] = ('Primary: val-selected TEST mean and sample std over the ten paired seeds; '
                                'test_best_across_seeds and test_peak_diagnostic are oracle diagnostics only.')
    atomic_json(output / 'summary.json', summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--make-manifest', action='store_true')
    p.add_argument('--berd-cache', type=Path)
    p.add_argument('--kdae-cache', type=Path)
    p.add_argument('--bone-root', type=Path)
    p.add_argument('--stage', choices=('A', 'B', 'extract', 'report'))
    p.add_argument('--worker', type=int, default=0)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--cpu-threads', type=int, default=1)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    if a.make_manifest:
        if a.manifest.exists():
            raise FileExistsError(a.manifest)
        if not all((a.berd_cache, a.kdae_cache, a.bone_root)):
            p.error('cache paths and bone root required')
        m = dict(
            version='frozen10-20261130-v1', jobs=make_jobs(), epochs=EPOCHS, batch_size=BATCH,
            amp_bfloat16=True, weight_decay=WEIGHT_DECAY, max_grad_norm=MAX_GRAD_NORM,
            bone_lr=.001, head=HEAD, seeds_search=list(SEEDS_SEARCH),
            seeds_fusion=list(SEEDS_FUSION), cnn_candidates=list(CNN_CANDIDATES),
            bones=list(BONES), datasets=list(DATASETS),
            bone_root=str(a.bone_root), external_models_sha256=sha256(Path(a.bone_root) / 'models.py'),
            caches={k: dict(path=str(v), sha256=sha256(v))
                    for k, v in (('berd', a.berd_cache), ('kdae', a.kdae_cache))},
            experiment_source_sha256=source_hashes(),
            protocol=('Staged frozen fusion. Stage A: native bones and at most four raw CNN candidates '
                      'trained independently from scratch on the joint caches, VAL-selected checkpoints. '
                      'Stage B: each branch frozen at its penultimate representation (strict head-key '
                      'stripping, TRAIN-fitted scaling), concatenated with the cached Qwen clip-mean, '
                      'small MLP head. CNN selection: equal-weight BERD+KDAE mean VAL macro F1 over '
                      'seeds 42-44 only. Reporting: per-dataset val-selected TEST mean/std over ten '
                      'paired seeds; TEST-best-across-seeds and TEST-peak are oracle diagnostics.'))
        atomic_json(a.manifest, m)
        print(json.dumps(dict(state='MANIFEST_CREATED', jobs=len(m['jobs']))), flush=True)
        return
    m = json.loads(a.manifest.read_text())
    if m['experiment_source_sha256'] != source_hashes():
        raise ValueError('experimental source changed')
    # Compare against the JSON-round-tripped plan: tuples (e.g. CNN dilation)
    # become lists in the manifest, so raw make_jobs() would never compare equal.
    expected_jobs = json.loads(json.dumps(make_jobs()))
    if m['jobs'] != expected_jobs:
        raise ValueError('job definitions differ from frozen plan')
    if a.stage == 'report':
        s = report(a.output)
        print(json.dumps(dict(state='REPORT_DONE', completed=s['completed'],
                               expected=s['expected_total'],
                               cnn_selected=s.get('cnn_selected_config'))), flush=True)
        return
    if a.stage == 'extract':
        from .frozen import extract_all
        extract_all(a, m)
        return
    if not 0 <= a.worker < a.workers:
        raise ValueError('invalid worker')
    if a.stage == 'A':
        from .branches import stage_a_worker
        stage_a_worker(a, m)
    elif a.stage == 'B':
        from .frozen import stage_b_worker
        stage_b_worker(a, m)
    else:
        p.error('--stage is required for worker execution')


if __name__ == '__main__':
    main()
