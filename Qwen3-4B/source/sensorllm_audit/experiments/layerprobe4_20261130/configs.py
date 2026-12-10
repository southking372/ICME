"""Predeclared four-condition Qwen depth probe over the frozen10 fusion protocol.

Layers are declared as fractional depths, resolved to concrete 1-based decoder
layer ids at extraction time by the pre-declared discovery rule (nearest
full-attention layer, ties toward shallower; pure fractional fallback). The
last layer is always included as the reference arm and pipeline check. The
fusion stage reuses frozen10's frozen bone/CNN features unchanged, so the
Qwen layer is the only varied input.
"""
from copy import deepcopy

SEEDS_SEARCH = (42, 43, 44)
SEEDS_FUSION = tuple(range(42, 52))
DATASETS = ('berd', 'kdae')
BONES = ('region-aware', 'stgcn-official', 'sstgcn-2s')
# key -> fractional depth of the anchor; 'last' is pinned to the final layer.
LAYER_ANCHORS = {'last': 1.0, 'q34': .75, 'mid': .5, 'q14': .25}
EPOCHS = 60
BATCH = 32
WEIGHT_DECAY = .01
MAX_GRAD_NORM = 1.
HEAD = dict(projection_dim=128, hidden_dims=[256], dropout=.5, layer_norm=True)
EXTRACT_BATCH = 16


def layer_keys():
    return tuple(LAYER_ANCHORS)


def make_jobs():
    """240 predeclared frozen head fits: 4 layer anchors x 3 bones x 10 seeds x 2 datasets."""
    jobs = []
    for dataset in DATASETS:
        for bone in BONES:
            for key in layer_keys():
                for seed in SEEDS_FUSION:
                    jobs.append(dict(id=f'{dataset}_{bone}_{key}_s{seed}', arm='layer_head',
                                     dataset=dataset, bone=bone, layer=key, seed=seed, config=None))
    return jobs


def select_layer(results):
    """Predeclared rule: argmax equal-weight BERD+KDAE mean of seeds-42-44 mean
    VAL macro F1 across the four layer anchors. results: loaded result rows."""
    table = {}
    for r in results:
        j = r['job']
        if j['arm'] != 'layer_head' or j['seed'] not in SEEDS_SEARCH or not r.get('complete'):
            continue
        table.setdefault(j['layer'], {}).setdefault(j['dataset'], []).append(
            r['val_selected_validation']['macro_f1'])
    candidates = []
    for key in layer_keys():
        per_ds = table.get(key, {})
        vals = [float(sum(per_ds[ds]) / len(per_ds[ds])) for ds in DATASETS if ds in per_ds]
        if len(vals) != len(DATASETS):
            continue
        candidates.append((float(sum(vals) / len(vals)), key))
    if not candidates:
        return None
    return max(candidates)[1]
