"""Predeclared staged-frozen plan: branch search (<=4 conditions) then 10-seed frozen fusion.

Stage A trains branches independently and honestly (VAL-selected checkpoints):
- native skeleton baselines: region-aware / stgcn-official / sstgcn-2s;
- raw-motion TSTM CNN: at most four candidate configurations.
Stage B freezes every branch at its own penultimate representation, concatenates
with the cached Qwen clip-mean, and trains a small MLP head.
Selection uses only seeds 42-44; the fusion stage pairs all ten seeds 42-51.
"""
from copy import deepcopy

SEEDS_SEARCH = (42, 43, 44)
SEEDS_FUSION = tuple(range(42, 52))
DATASETS = ('berd', 'kdae')
BONES = ('region-aware', 'stgcn-official', 'sstgcn-2s')
EPOCHS = 60
BATCH = 32
WEIGHT_DECAY = .01
MAX_GRAD_NORM = 1.
BONE_LR = .001
# F08-mirroring head: per-branch 128 projection, one 256 hidden layer, dropout .5.
HEAD = dict(projection_dim=128, hidden_dims=[256], dropout=.5, layer_norm=True)
MIN_FREE_MIB = 3000

# Frozen verbatim from sensorllm_audit/tstm/strong_readout_search.py CONFIGS;
# cluster unit tests assert exact equality with the historical declarations.
_CNN_TABLE = {
    'w48do': dict(name='w48do', width=48, kernel=5, dilation=(1,), thirds=False, lr=.003, dropout=.2),
    'w48':   dict(name='w48',   width=48, kernel=5, dilation=(1,), thirds=False, lr=.003, dropout=0.),
    'k9':    dict(name='k9',     width=16, kernel=9, dilation=(1,), thirds=False, lr=.003, dropout=0.),
    'w64':   dict(name='w64',   width=64, kernel=5, dilation=(1,), thirds=False, lr=.003, dropout=0.),
}
CNN_CANDIDATES = ('w48do', 'w48', 'k9', 'w64')


def cnn_configs():
    if len(set(CNN_CANDIDATES)) != len(CNN_CANDIDATES) or len(CNN_CANDIDATES) > 4:
        raise ValueError('at most four distinct CNN candidates allowed')
    return [deepcopy(_CNN_TABLE[n]) for n in CNN_CANDIDATES]


def make_jobs():
    """200 predeclared fits: 60 native bones, 80 CNN-only, 60 frozen heads."""
    jobs = []
    for dataset in DATASETS:
        for bone in BONES:
            for seed in SEEDS_FUSION:
                jobs.append(dict(id=f'{dataset}_{bone}_native_s{seed}', arm='bone_native',
                                 dataset=dataset, bone=bone, seed=seed, config=None))
        for config in cnn_configs():
            for seed in SEEDS_FUSION:
                jobs.append(dict(id=f'{dataset}_cnn_{config["name"]}_s{seed}', arm='cnn_only',
                                 dataset=dataset, bone=None, seed=seed, config=deepcopy(config)))
        for bone in BONES:
            for seed in SEEDS_FUSION:
                # The CNN branch of every head fit is the runtime output of the
                # predeclared selection rule (equal-weight mean VAL over seeds
                # 42-44, both datasets); it is never chosen on TEST.
                jobs.append(dict(id=f'{dataset}_{bone}_frozen_s{seed}', arm='frozen_head',
                                 dataset=dataset, bone=bone, seed=seed, config=None))
    return jobs


def select_cnn_config(results):
    """Predeclared rule: argmax equal-weight BERD+KDAE mean of the seeds-42-44
    mean VAL macro F1 of cnn_only fits. results: iterable of loaded result rows."""
    table = {}
    for r in results:
        j = r['job']
        if j['arm'] != 'cnn_only' or j['seed'] not in SEEDS_SEARCH or not r.get('complete'):
            continue
        name = j['config']['name']
        table.setdefault(name, {}).setdefault(j['dataset'], []).append(
            r['val_selected_validation']['macro_f1'])
    candidates = []
    for name in CNN_CANDIDATES:
        per_ds = table.get(name, {})
        vals = [float(sum(per_ds[ds]) / len(per_ds[ds])) for ds in DATASETS if ds in per_ds]
        if len(vals) != len(DATASETS):
            continue
        candidates.append((float(sum(vals) / len(vals)), name))
    if not candidates:
        return None
    return max(candidates)[1]
